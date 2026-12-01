import h5py
import numpy as np
import cupy as cp
from typing import Tuple, List, Optional
import torch
import torch.distributed as dist
from torch.utils.data import Dataset
from operator_learning.utils.misc import print_rank0

class PICDataset(Dataset):

    def __init__(self, dataFile, **kwargs):
        """
        Dataset reader and getitem for PIC data

        Args:
            dataFile (hdf5): data file

        """

        self.dataFile = dataFile
        self._file = None
        self.dataClass = kwargs.get('dataClass', 'pic')

        # used for TP particle-sharding; each rank reads its own shard
        # of the particle dimension directly from HDF5 file, the full
        # particle array is never materialized on any single rank
        self.tp_rank = kwargs.get('tp_rank', 0)
        self.tp_size = kwargs.get('tp_size', 1)

        # precompute shard boundaries once to avoid per-sample redundant HDF5 metadata reads
        if self.tp_size > 1:
            nParticles = self.inputs.shape[-1] # only retrieves metadata from h5py.Dataset object, does not read
            assert nParticles % self.tp_size == 0, \
                f"nParticle ({nParticles}) must be divisible by tp_size ({self.tp_size})"
            particles_per_tp = nParticles // self.tp_size
            self.shard_start = self.tp_rank * particles_per_tp
            self.shard_end = self.shard_start + particles_per_tp
        else:
            self.shard_start = 0
            self.shard_end = None

        if self.nDim == 2:
            self.kY = kwargs.get('kY', 12)
        else:
            self.kY = kwargs.get('kY', 12)
            self.kZ = kwargs.get('kZ', 12)

        self.kX = kwargs.get('kX', 12)

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_file'] = None  # remove the h5py file before pickling
        return state

    @property
    def file(self):
        if self._file is None:
            self._file = h5py.File(self.dataFile, 'r')
        return self._file

    @property
    def inputs(self):
        return self.file['inputs']

    @property
    def outputs(self):
        return self.file['outputs']

    @property
    def nDim(self):
        return int(self.infos['nDim'][()])

    @property
    def outType(self):
        return self._decode(self.infos['outType'][()])

    @property
    def outScaling(self):
        return float(self.infos['outScaling'][()])

    def __len__(self):
        assert len(self.inputs) == len(self.outputs), \
            f"different sample number for inputs and outputs ({len(self.inputs)},{len(self.outputs)})"
        return len(self.inputs)

    def __getitem__(self, idx):
        inpt, outp = self.sample(idx)
        return torch.tensor(inpt), torch.tensor(outp)

    def __del__(self):
        try:
            if self._file is not None:
                self._file.close()
        except Exception:
            pass

    def sample(self, idx):
        return self.inputs[idx, :, self.shard_start:self.shard_end], \
               self.outputs[idx, :, self.shard_start:self.shard_end]

    @property
    def infos(self):
        return self.file["infos"]

    @property
    def output_prop(self):
        mean = self.infos['output_mean'][()]
        std = self.infos['output_std'][()]
        return mean, std

    def calc_minSlice(self, n, modes):
        """
        Finding min number of points to satisfy
        n/2 + 1 >= fourier modes
        """
        slice_min = 2*(modes-1)
        if slice_min < n:
            return slice_min
        else:
            print_rank0("Insufficient number of points to slice")
            return 0

    def _decode(self, val):
        """Helper to decode HDF5 bytes into Python strings"""
        if isinstance(val, (bytes, bytearray)):
            return val.decode("utf-8")
        if isinstance(val, (list, tuple, np.ndarray)):
            return [ self._decode(v) for v in val ]
        return val

    def printInfos(self):
        print_rank0("### Dataset Infos ###")
        infos = self.infos
        print_rank0(f" -- nDim : {self.nDim}")
        print_rank0(f" -- inputKeys : {self._decode(infos['input_keys'][()])}")
        print_rank0(f" -- inputShape : {infos['input_shape'][()]}")
        print_rank0(f" -- outputKeys : {self._decode(infos['output_keys'][()])}")
        print_rank0(f" -- outputShape : {infos['output_shape'][()]}")
        print_rank0(f" -- outputMean : {infos['output_mean'][()]}")
        print_rank0(f" -- outputStd : {infos['output_std'][()]}")
        print_rank0(f" -- outType : {self._decode(infos['outType'][()])}")
        print_rank0(f" -- outScaling : {infos['outScaling'][()]:1.2g}")

def get_xp(x):
    return cp.get_array_module(x)  # returns np or cp automatically


def normalize_per_sample(data: cp.ndarray) -> cp.ndarray:
    """
    Normalize each sample independently to the [0, 1] range.
    """
    xp = cp.get_array_module(data)
    data_min = data.min(axis=1, keepdims=True)
    data_max = data.max(axis=1, keepdims=True)
    #denom = cp.where(data_max > data_min, data_max - data_min, 1.0)
    denom = xp.where(data_max > data_min, data_max - data_min, xp.ones_like(data_max))
    new_data = (data - data_min) / denom
    return new_data

def normalize_per_sample_torch(data: torch.Tensor):

    data_min = data.min(dim=1, keepdim=True).values
    data_max = data.max(dim=1, keepdim=True).values
    
    denom = torch.where(
        data_max > data_min,
        data_max - data_min,
        torch.ones_like(data_max)
    )
    new_data = (data - data_min) / denom
    return new_data

def normalize_per_sample_distributed(data: cp.ndarray, tp_mesh) -> cp.ndarray:
    """
    Normalize to [0,1] using global min/max across all TP ranks.
    data shape: (1, dim, N_local) CuPy array
    """
    local_min = data.min(axis=2, keepdims=True)  # (1, dim, 1)
    local_max = data.max(axis=2, keepdims=True)  # (1, dim, 1)

    # zero-copy from CuPy to PyTorch tensor, without copying over CPU
    # need pytorch for all_reduce, which accepts only pytorch tensors
    t_min = torch.from_dlpack(local_min.toDlpack())
    t_max = torch.from_dlpack(local_max.toDlpack())

    # all_reduce to get global max/min
    dist.all_reduce(t_min, op=dist.ReduceOp.MIN, group=tp_mesh.get_group())
    dist.all_reduce(t_max, op=dist.ReduceOp.MAX, group=tp_mesh.get_group())
    
    # back to CuPy
    global_min = cp.from_dlpack(torch.utils.dlpack.to_dlpack(t_min))
    global_max = cp.from_dlpack(torch.utils.dlpack.to_dlpack(t_max))

    # guard against division by 0 when max = min and normalize
    denom = cp.where(global_max > global_min, global_max - global_min, 1.0)
    return (data - global_min) / denom

def normalize_global_zscore(data: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """
    Normalize the entire dataset with global z-score normalization.
    """
    mean = np.mean(data)
    std = np.std(data)
    return (data - mean) / std, mean, std


def load_h5Dataset(file_path: str, keys: List[str], iEnd: Optional[int] = None, step: int = 1) -> List[np.ndarray]:
    """
    Load datasets from HDF5 file.

    Args:
        file_path: HDF5 file path
        keys: list of dataset keys
        iEnd: slicing end for weak Landau dataset
        step: subsampling stride

    Returns:
        List of numpy arrays
    """
    datasets = []
    with h5py.File(file_path, "r") as f:
        for key in keys:
            #data = f[key][:(iEnd if key == 'pos_weakLandau' or key == 'Eout_weakLandau' else None):step, :]
            #if (key == 'pos_tsi_pif_500k' or key == 'Eout_tsi_pif_500k'):
            #    data = f[key][iEnd:None:1, ::step]
            #else:
            data = f[key][:iEnd:1, ::step]
            datasets.append(np.array(data, dtype=np.float32))
    return datasets

def percentage_difference(truth, test):
    """
    Compute relative errors
    """
    difference = torch.mean(torch.abs(truth - test))/torch.mean(torch.abs(truth)) * 100
    return difference.item()

def createDatasetFromPIC(picFile: str,
                         dataFile: str,
                         iEnd: Optional[int] = None,
                         step: int = 1,
                         nDim: int = 1,
                         outType: str = 'solution',
                         outScaling: float = 1.0):
    # tested for 1D, 2D and 3D
    assert nDim in (1,2,3), 'tested for 1D, 2D and 3D'
    #2D PIC + cyclotron PIF dataset
    #input_keys = ["pos_weakLandau_500k", "pos_strongLandau_500k", "pos_tsi_500k", "pos_bti_500k", "pos_cyclotron_pif_500k"]
    #output_keys = ["Eout_weakLandau_500k", "Eout_strongLandau_500k", "Eout_tsi_500k", "Eout_bti_500k", "Eout_cyclotron_pif_500k"]
    
    #2D PIF dataset
    #input_keys = ["pos_weakLandau_pif_500k", "pos_strongLandau_pif_500k", "pos_tsi_pif_500k", "pos_bti_pif_500k", "pos_cyclotron_pif_500k"]
    #output_keys = ["Eout_weakLandau_pif_500k", "Eout_strongLandau_pif_500k", "Eout_tsi_pif_500k", "Eout_bti_pif_500k", "Eout_cyclotron_pif_500k"]

    #2D PEPC cyclotron
    #input_keys = ["pos_cyclotron_pepc_500k"]
    #output_keys = ["Eout_cyclotron_pepc_500k"]
    
    #2D PIF weakLandau dataset for error scaling
    #input_keys = ["pos_weakLandau_pif_800k"]
    #output_keys = ["Eout_weakLandau_pif_800k"]
    
    #2D PIF+PIC+BH dataset for error scaling
    #input_keys = ["weakLandau/pos_pif", "strongLandau/pos_pif", "tsi/pos_pic", "bti/pos_pic", "cyclotron/pos_cyclotron_pepc_500k"]
    #output_keys = ["weakLandau/Eout_pif", "strongLandau/Eout_pif", "tsi/Eout_pic", "bti/Eout_pic", "cyclotron/Eout_cyclotron_pepc_500k"]

    #3D PIF+PIC+BH dataset for error scaling
    #input_keys = ["weakLandau/pos_bh", "strongLandau/pos_bh", "tsi/pos_pif", "bti/pos_pif", "penning/pos_pic"]
    #output_keys = ["weakLandau/Eout_bh", "strongLandau/Eout_bh", "tsi/Eout_pif", "bti/Eout_pif", "penning/Eout_pic"]
    
    #3D BH+PIF dataset for error scaling
    input_keys = ["weakLandau/pos_bh", "strongLandau/pos_bh", "tsi/pos_pif", "bti/pos_pif"]
    output_keys = ["weakLandau/Eout_bh", "strongLandau/Eout_bh", "tsi/Eout_pif", "bti/Eout_pif"]
    #3D BH + PIF dataset
    #input_keys = ["pos_weakLandau_bh_100k", "pos_strongLandau_pif_100k", "pos_penning_pif_100k"]
    #output_keys = ["Eout_weakLandau_bh_100k", "Eout_strongLandau_pif_100k", "Eout_penning_pif_100k"]

    #3D BH + PIF + PIC dataset
    #input_keys = ["pos_weakLandau_bh_100k", "pos_strongLandau_bh_100k", "pos_tsi_pif_100k", "pos_bti_pif_100k", "pos_penning_pic_100k"]
    #output_keys = ["Eout_weakLandau_bh_100k", "Eout_strongLandau_bh_100k", "Eout_tsi_pif_100k", "Eout_bti_pif_100k", "Eout_penning_pic_100k"]

    #3D PEPC dataset
    #input_keys = ["pos_weakLandau_ocp_pepc_100k", "pos_strongLandau_ocp_pepc_100k", "pos_tsi_ocp_pepc_100k", "pos_bti_ocp_pepc_100k"]
    #output_keys = ["Eout_weakLandau_ocp_pepc_100k", "Eout_strongLandau_ocp_pepc_100k", "Eout_tsi_ocp_pepc_100k", "Eout_bti_ocp_pepc_100k"]

    #1D PIF dataset
    #input_keys = ["pos_weakLandau", "pos_strongLandau", "pos_tsi", "pos_bti"]
    #output_keys = ["Eout_weakLandau", "Eout_strongLandau", "Eout_tsi", "Eout_bti"]

    #3D PIF dataset
    #input_keys = ["pos_strongLandau_pif_100k", "pos_penning_pif_100k"]
    #output_keys = ["Eout_strongLandau_pif_100k", "Eout_penning_pif_100k"]

    #3D PIC Penning trap dataset
    #input_keys = ["pos_pic"]
    #output_keys = ["Eout_pic"]
    # Load inputs and outputs
    inputs_list = load_h5Dataset(picFile, input_keys, iEnd, step)
    outputs_list = load_h5Dataset(picFile, output_keys, iEnd, step)


    inp = np.concatenate(inputs_list, axis=0) # 1D: (timestep, position), 2D: (timestep, position, dim)
    outp = np.concatenate(outputs_list, axis=0)  # 1D: (timstep, electricField), 2D: (timestep, electricField, dim)
    if nDim == 1:
        inp = inp[:, np.newaxis, :]  # timestep, channel=1, position
        outputs = outp[:, np.newaxis, :]  # timestep, channel=1, electricField
    else:
        inp = inp.swapaxes(-1,-2)  # (timstep, channel=dim, position)
        outputs = outp.swapaxes(-1,-2)   # (timstep, channel=dim, electricField)


    q1_xsize = sum(t.shape[0] for t in inputs_list[:3])
    #q1_xsize = sum(t.shape[0] for t in inputs_list[:1])
    # Scale by \alpha = Q_tot for 1D, \alpha = Q_tot / sqrt(L_x*L_y) for 2D and \alpha = Q_tot / (L_x*L_y*L_z)^(2/3) for 3D. 
    # For weakLandau, strongLandau, bump-on-tail instability and two-stream instability it boils down to 
    # \alpha = -L irrespective of dimensions
    #outputs[:q1_xsize,:,:] = outputs[:q1_xsize,:,:] / (-(10))
    outputs[:q1_xsize,:,:] = outputs[:q1_xsize,:,:] / (-(2 * np.pi / 0.5))
    #outputs[:q1_xsize,:,:] = outputs[:q1_xsize,:,:] / (-(1562.5 / (25**2)))
    #outputs[q1_xsize:(q1_xsize + inputs_list[2].shape[0]),:,:] = outputs[q1_xsize:(q1_xsize + inputs_list[2].shape[0]),:,:] / (-(2 * np.pi / (0.5 * 0.1)))
    #outputs[(q1_xsize + inputs_list[2].shape[0]):,:,:] = outputs[(q1_xsize + inputs_list[2].shape[0]):,:,:] / (-(2 * np.pi / (0.21 * (1 / np.sqrt(2)))))
    outputs[q1_xsize:(q1_xsize + inputs_list[3].shape[0]),:,:] = outputs[q1_xsize:(q1_xsize + inputs_list[3].shape[0]),:,:] / (-(2 * np.pi / 0.21))
    #outputs[q1_xsize:,:,:] = outputs[q1_xsize:,:,:] / (-(1562.5 / (25**2))) # Q_tot = -1562.5 and L_x=L_y=L_z=25 for Penning trap
    #outputs[(q1_xsize + inputs_list[3].shape[0]):,:,:] = outputs[(q1_xsize + inputs_list[3].shape[0]):,:,:] / (-10)
    outputs[(q1_xsize + inputs_list[3].shape[0]):,:,:] = outputs[(q1_xsize + inputs_list[3].shape[0]):,:,:] / (-(1562.5 / (25**2))) # Q_tot = -1562.5 and L_x=L_y=L_z=25 for Penning trap

    # Shuffle timestep
    inputs = inp
    perm = np.random.permutation(inputs.shape[0])
    inputs = inputs[perm]      # shape: (timestep, dim, features)
    outputs = outputs[perm]    # shape: (timestep, dim, field)

    # Normalize
    inputs[:, 0, :] = normalize_per_sample(inputs[:, 0, :])
    outputs[:, 0, :], meanEx, stdEx = normalize_global_zscore(outputs[:, 0, :])
    if nDim > 1:
        inputs[:, 1, :] = normalize_per_sample(inputs[:, 1, :])
        outputs[:, 1, :], meanEy, stdEy = normalize_global_zscore(outputs[:, 1, :])
    if nDim > 2:
        inputs[:, 2, :] = normalize_per_sample(inputs[:, 2, :])
        outputs[:, 2, :], meanEz, stdEz = normalize_global_zscore(outputs[:, 2, :])

    with h5py.File(dataFile, "w") as dataset:
        infoParams = {
            "nDim": nDim,
            "input_keys": input_keys,
            "output_keys": output_keys,
            "input_shape": inputs.shape,
            "output_shape": outputs.shape,
            "outType" : outType,
            "outScaling": outScaling,
        }
        if nDim == 1:
            infoParams.update({
                "output_mean": meanEx,
                "output_std": stdEx
                })
        elif nDim == 2:
            infoParams.update({
                "output_mean": (meanEx, meanEy),
                "output_std": (stdEx, stdEy)
                })
        else:
            infoParams.update({
                "output_mean": (meanEx, meanEy, meanEz),
                "output_std": (stdEx, stdEy, stdEz)
                })

        for name, val in infoParams.items():
            try:
                dataset.create_dataset(f"infos/{name}", data=np.asarray(val))
            except Exception:
                dataset.create_dataset(f"infos/{name}", data=val)

        # Datasets
        dataset.create_dataset("inputs", data=inputs)
        dataset.create_dataset("outputs", data=outputs)

    print(" -- done !")
