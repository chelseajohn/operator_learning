import os
import time
import numpy as np
from pathlib import Path
from collections import OrderedDict
from statistics import mean
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed._tensor.device_mesh import init_device_mesh
from torch.utils.tensorboard import SummaryWriter
import torch.profiler as tprof
import torch.cuda.nvtx as nvtx
from operator_learning.data import getDataLoaders
from operator_learning.model import FNO
from operator_learning.loss import LOSSES_CLASSES
from operator_learning.utils.communication import Communicator, get_rank
from operator_learning.utils.misc import (
    print_rank0,
    NoScale,
    compile_timing,
    optimizer_step, 
    scheduler_step,
    register_dtype_hooks,
    enable_tf32_only_on_a100,
    set_tf32,
    count_flops,
    clone_grads,
    clone_state_dict,
    _dump_tensor
)

class FourierNeuralOperator:

    TRAIN_DIR = None
    LOSSES_FILE = 'loss.txt'
    USE_TENSORBOARD = True

    def __init__(self, data:dict=None, model:dict=None, optim:dict=None,
                lr_scheduler:dict=None, parallel_strategy:dict=None,
                loss:dict=None, profile:dict=None, checkpoint=None, evalConfig:dict=None,
                eval_only=False, debug=False, device=None, benchmark=False, use_complex_amp=False,
                use_amp=False, compile=False, compile_mode='default', data_class='pic', 
                model_dtype=torch.float32, fno_dtype=torch.float32):

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
        self.rank = int(os.getenv('RANK', '0'))
        self.world_size = int(os.getenv('WORLD_SIZE', '1'))
        self.debug = debug
        self.benchmark = benchmark
        self.fno_dtype = fno_dtype
        self.tf32 = False   # TF32 at inference (__call__); set by the caller, e.g. eval option tf32
        self.model_dtype = model_dtype   # FNO_DSE layer is kept in fno_dtype, choose float32 or float64 for other layers
        self.use_amp = use_amp
        self.use_complex_amp = use_complex_amp  # explicit casting to Float16 for complex numbers
        assert not (use_complex_amp and not use_amp), "use_complex_amp=True requires use_amp=True"

        self.compile = compile
        self.compile_mode = compile_mode

        if isinstance(self.device, torch.device):
            self.autocast_device_type = self.device.type
        else:
            self.autocast_device_type = "cuda" if "cuda" in self.device else "cpu"

        if use_amp:
            print_rank0(f'Using mixed precision FP32/FP16 only for real weights')
            self.scaler = torch.amp.GradScaler(self.autocast_device_type, enabled=use_amp)
        else:
            self.scaler = NoScale()

        if profile is not None:
            self.enable_profile = profile['enableProfiler']
            self.profiler_type = profile['profiler']
            self.profiler_dir = profile['profileDir']
            if self.profiler_type == "torch":
                activities = [tprof.ProfilerActivity.CPU]
                if torch.cuda.is_available():
                    activities.append(tprof.ProfilerActivity.CUDA)
                self.profiler = tprof.profile(
                    activities=activities,
                    schedule=tprof.schedule(skip_first=0, wait=0, warmup=1, active=2, repeat=1),
                    on_trace_ready=tprof.tensorboard_trace_handler(self.profiler_dir),
                    record_shapes=False,
                    profile_memory=True,
                    with_stack=False,
                    with_flops=True,
                    with_modules=True
                )
                print_rank0(f"[Profiler] Torch profiler enabled, results will be written to {self.profiler_dir}")
        else:
            self.enable_profile = False
            self.profiler_type = None
            self.profiler = None

        if parallel_strategy is not None:
            gpus_per_node = parallel_strategy.get("gpus_per_node", 4)
            self.DDP_enabled = parallel_strategy.get("ddp", False)
            # Tensor Parallel implemented only for PIC problem with DSE transform
            self.TP_enabled = parallel_strategy.get("tp", False)
            self.tp_size = parallel_strategy.get("tp_size", 2) if self.TP_enabled else 1
            self.dp_size = 1
            self.effective_dp_size = 1
            self.tp_mesh = None
            self.shard_idx = 0
    
            if self.DDP_enabled or self.TP_enabled:
                self.communicator = Communicator(gpus_per_node, self.rank)
                self.world_size = self.communicator.world_size
                assert  self.world_size > 1, 'More than 1 GPU required for ditributed training'
                self.device = self.communicator.device
                self.rank = self.communicator.rank
                self.local_rank = self.communicator.local_rank
                self.dp_size = self.world_size
                self.dp_group = None
                self.effective_dp_size = self.world_size
                print_rank0(f'Using DDP with {self.dp_size} GPUs and Input sharding with {self.tp_size} GPUs.')
    

            if self.TP_enabled:
                assert (
                        self.world_size % self.tp_size == 0
                    ), f"World size {self.world_size} needs to be divisible by TP size {self.tp_size}"
                assert (self.DDP_enabled == True), f"Cannot perform input sharding without DDP!"
                self.shard_idx = self.rank % self.tp_size
                self.effective_dp_size = self.world_size // self.tp_size  
                self.device_mesh = init_device_mesh(device_type=self.autocast_device_type,
                                                mesh_shape=(self.effective_dp_size, self.tp_size),
                                                mesh_dim_names=("dp", "tp")
                                                )
                self.effective_dp_mesh = self.device_mesh["dp"]
                self.dp_group = self.effective_dp_mesh.get_group()
                self.tp_mesh = self.device_mesh["tp"]
                self.tp_rank = self.tp_mesh.get_local_rank()
                
                print_rank0(f'Using an effective DDP size: {self.effective_dp_size}')
        else:
            self.DDP_enabled = False
            self.TP_enabled = False
            self.effective_dp_size = 1
            self.tp_size = 1
            self.tp_mesh = None
            self.dp_group= None
            self.shard_idx = 0 

        # ozaki hook check
        maps   = open("/proc/self/maps").read()
        OZAKI  = "libgemmul8" in maps
        if OZAKI:
            print_rank0("OZAKI-II GEMMul8 : ACTIVE")
            for k, v in sorted(os.environ.items()):
                if k.startswith("GEMMUL8"):
                    print_rank0(f"{k}={v}")
        else:
            print_rank0("OZAKI-II GEMMul8 : OFF")
       
        # ozaki cublas check
        print_rank0(
            f"CUBLAS_EMULATE_DOUBLE_PRECISION: "
            f"{os.getenv('CUBLAS_EMULATE_DOUBLE_PRECISION', '<unset>')}"
        )
        print_rank0(
            f"CUBLAS_EMULATE_SINGLE_PRECISION: "
            f"{os.getenv('CUBLAS_EMULATE_SINGLE_PRECISION', '<unset>')}"
        )
        print_rank0(
            f"CUBLAS_EMULATION_STRATEGY: "
            f"{os.getenv('CUBLAS_EMULATION_STRATEGY', '<unset>')}"
        )
        print_rank0(
            f"CUBLAS_FIXEDPOINT_EMULATION_MANTISSA_BIT_COUNT: "
            f"{os.getenv('CUBLAS_FIXEDPOINT_EMULATION_MANTISSA_BIT_COUNT', '<unset>')}"
        )

        # Evaluation-only mode
        if eval_only:
            assert checkpoint is not None, "Checkpoint required for evaluation mode"
            if model is not None:
                self.modelConfig = model
            self.dataset = None
            self.dataClass = data_class
            self.load(checkpoint, modelOnly=True, evalConfig=evalConfig)
            return

        # Data loading
        assert "dataFile" in data, "Missing dataFile in data config"
        self.data_config = data.copy()
        self.xStep = self.data_config.pop("xStep", 1)
        self.yStep = self.data_config.pop("yStep", 1)
        self.zStep = self.data_config.pop("zStep", 1)
        self.data_config.pop("outType", 'solution')
        self.data_config.pop("outScaling", 1.0)
        self.use_domain_sampling = True if self.data_config['sampling_mode'] is not None else False  # only for RBC 2D
        self.dataClass = data['dataClass']
        self.accum_steps = self.data_config.pop("gas", 1)


        # sample RBC: [batchSize, channel, nX, nY, (nZ)], sample PIC: [batchSize, channel, dim]
        self.trainLoader, self.valLoader, self.dataset, self.train_sampler, self.val_sampler = getDataLoaders(
                                                                        **self.data_config,
                                                                         kX=model['kX'], kY=model['kY'], 
                                                                         kZ=model['kZ'], dp_size=self.effective_dp_size,
                                                                         tp_size=self.tp_size, tp_rank=self.shard_idx,
                                                                         accum_steps=self.accum_steps
                                                                        )
        print_rank0(f"Using gradient accumulation in steps of {self.accum_steps} with local batchsize {self.trainLoader.batch_size}")
        self.outType = self.dataset.outType
        self.outScaling = self.dataset.outScaling

        # Loss
        if loss is None:    # Use default settings
            loss = {
                "name": "VectorNormLoss",
                "absolute": False,
            }
        assert "name" in loss, "Loss config must have a 'name'"
        self.loss_config = loss.copy()
        loss_class = LOSSES_CLASSES.get(self.loss_config.pop("name"))
        if loss_class is None:
            raise NotImplementedError(f"Unknown loss type, available are {list(LOSSES_CLASSES.keys())}")

        self.lossFunction = loss_class(**self.loss_config, device=self.device)

        # Loss tracking
        if self.dataClass == 'rbc':
            self.losses = {
                "model": {"valid": -1, "train": -1},
                "id": {"valid": self.idLoss("valid"), "train": self.idLoss("train")},
            }
        else:
            self.losses = {
                "model": {"valid": -1, "train": -1}
            }

        print_rank0("### Model Infos ###")

        if checkpoint is not None:
            self.load(checkpoint)
        else:
            self.setupModel(model)
            self.setupOptimizer(optim)
            self.setupLRScheduler(lr_scheduler)
            self.epochs = 0

        self.tCompEpoch = 0
        self.gradientNormEpoch = 0.0
        self.writer = SummaryWriter(self.fullPath("tensorboard")) if self.USE_TENSORBOARD else None

    # -------------------------------------------------------------------------
    # Setup and utility methods
    # -------------------------------------------------------------------------
    def setupModel(self, model_config):
        self.model = FNO(**model_config, dataset=self.dataset, dataClass=self.dataClass,
                          use_complex_amp=self.use_complex_amp, device=self.device, 
                          tp_mesh=self.tp_mesh, dtype=self.model_dtype, 
                          fno_dtype=self.fno_dtype).to(self.device)

        # hooks = register_dtype_hooks(self.model)
        self.modelConfig = model_config.copy()
        print_rank0(self.modelConfig)
        model_df = self.model.print_size()
        print_rank0(model_df)
        if self.DDP_enabled:
            self.model = DDP(self.model, 
                             device_ids=[self.local_rank],
                             process_group=None,  # default: init_process_group
                             broadcast_buffers=True
                            )
        torch.cuda.empty_cache()

    def setupOptimizer(self, optim_config=None):
        self.optim_config = optim_config.copy() or {"name": "adam", "lr": 1e-4, "weight_decay": 1e-5}
        name = self.optim_config.pop("name")
        optim_class = {
            "adam": torch.optim.Adam,
            "adamW": torch.optim.AdamW,
        }.get(name)

        if optim_class is None:
            raise ValueError(f"Unknown optimizer: {name}")

        self.optimizer = optim_class(self.model.parameters(), **self.optim_config)
        self.optimConfig = optim_config
        self.optim = name

    def setupLRScheduler(self,lr_scheduler=None):
        if lr_scheduler is None:
            lr_scheduler = {"scheduler": "ConstantLR", "factor": 1.0, "total_iters": 10**12}
        self.scheduler_config = lr_scheduler.copy()
        scheduler = self.scheduler_config.pop('scheduler')
        self.scheduler_name = scheduler
        if scheduler == "StepLR":
            self.lr_scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, **self.scheduler_config)
        elif scheduler == "CosAnnealingLR":
            self.lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, **self.scheduler_config)
        elif scheduler == 'ConstantLR':
            self.lr_scheduler = torch.optim.lr_scheduler.ConstantLR(self.optimizer, **self.scheduler_config)
        else:
            raise ValueError(f"LR scheduler {scheduler} not implemented yet")

    def idLoss(self, dataset_type="valid"):  # Relevant only for RBC problem
        loader = self.valLoader if dataset_type == "valid" else self.trainLoader
        total_loss = 0.0
        nBatches = len(loader)
        data_iter = iter(loader)

        if self.use_domain_sampling and not self.data_config['pad_to_fullGrid']:
            # [nBatches=nPatch_per_sample, batchSize=nSamples/nBatches, channel, nX, ny]
            inp_list, out_list = next(data_iter)
            nBatches = len(inp_list)

        with torch.no_grad():
            for iBatch in range(nBatches):
                if self.use_domain_sampling and not self.data_config['pad_to_fullGrid']:
                    inputs, outputs = (inp_list[iBatch], out_list[iBatch])
                else:
                    inputs, outputs = next(data_iter)
                if self.outType == "solution":
                    loss = self.lossFunction(inputs, outputs)
                elif self.outType == "update":
                    loss = self.lossFunction(torch.zeros_like(inputs), outputs)
                else:
                    raise ValueError(f"Invalid outType: {self.outType}")
                total_loss += loss.item()

        return total_loss / nBatches

    # -------------------------------------------------------------------------
    # Training methods
    # -------------------------------------------------------------------------
    def train(self):
        model = self.model.train()
        optimizer = self.optimizer
        scheduler = self.lr_scheduler

        if self.benchmark:
            fwd_peak_mem = []
            bwd_peak_mem = []
            fwd_reserv_mem = []
            bwd_reserv_mem = []

        # Epoch
        if self.enable_profile:
            if self.profiler_type == "torch":
                self.profiler.start()
            nvtx.range_push(f"TrainEpoch_{self.epochs}")

        nBatches = len(self.trainLoader)
        data_iter = iter(self.trainLoader)
        total_loss = 0.0
        gradsEpoch = 0.0
        if self.dataClass == 'rbc':
            idLoss = self.losses['id']['train']
        else:
            idLoss = 0.0    # not relevant for PIC

        if self.use_domain_sampling and not self.data_config['pad_to_fullGrid']:  # only for RBC2D
            # [nBatches=nPatch_per_sample, batchSize=nSamples/nBatches, channel, nX, ny]
            inp_list, out_list = next(data_iter)
            nBatches = len(inp_list)
        
        start_epoch_time = time.perf_counter()
        optimizer.zero_grad()
        for iBatch in range(nBatches):
            # Batch
            with torch.autocast(device_type=self.autocast_device_type, dtype=torch.float16, enabled=self.use_amp):
                if self.use_domain_sampling and not self.data_config['pad_to_fullGrid']:
                    data = (inp_list[iBatch], out_list[iBatch])
                else:
                    data = next(data_iter)
                   
                if self.dataClass == 'pic':
                    #data[0] and data[1] already contain this rank's particle shard
                    #(slicing in PICDataset.sample())
                    # per sample normalised to (0,1)
                    inp = data[0].to(self.device)
                    ref = data[1].to(self.device)
                    # dim = inp.shape[1]
                    # pos_min = torch.amin(inp, dim=(0,2))
                    # pos_max = torch.amax(inp, dim=(0,2))
                    # if self.TP_enabled:
                    #     tp_group = self.tp_mesh.get_group()
                    #     dist.all_reduce(pos_min, op=dist.ReduceOp.MIN, group=tp_group)
                    #     dist.all_reduce(pos_max, op=dist.ReduceOp.MAX, group=tp_group)
                    #     print(f'[Rank {self.rank}]: start_idx={start}, end_idx={end}')
                    # x_pos_min, x_pos_max = pos_min[0], pos_max[0]
                    # y_pos_min, y_pos_max = (pos_min[1], pos_max[1]) if dim > 1 else (None, None)
                    # z_pos_min, z_pos_max = (pos_min[2], pos_max[2]) if dim > 2 else (None, None)
                else:
                    inp = data[0][..., ::self.xStep, ::self.yStep].to(self.device)
                    ref = data[1][..., ::self.xStep, ::self.yStep].to(self.device)

                if self.benchmark and iBatch == 0:
                    forward_flops, backward_flops, total_flops = count_flops(
                                                            model=model,
                                                            x=inp,
                                                            y=ref,
                                                            loss_fn=self.lossFunction,
                                                            device=self.device,
                                                            dtp_group=None,
                                                            ddp_enabled=self.DDP_enabled
                                                        )
                
                if self.debug:
                    param_before = clone_state_dict(model)

                # Forward pass
                if self.enable_profile:
                    nvtx.range_push("forward")
                pred = model(inp)
                if self.enable_profile:
                    nvtx.range_pop()   # end forward
    
                if iBatch == 0 and self.epochs == 1:
                    print_rank0(f'Shape of input/GPU: {inp.shape} and shape of ouput/GPU: {pred.shape}')

                if self.enable_profile:
                    nvtx.range_push("loss")
                loss = self.lossFunction(pred, ref)/self.accum_steps
                if self.TP_enabled:
                    # All-reduce for logging (detached, outside graph)
                    local_loss = loss.detach()
                    #if iBatch < 2:
                    #    print(f"[Rank: {self.rank}]: Train Batch {iBatch} in epoch {self.epochs} has tp_loss: {local_loss}\n")
                    dist.all_reduce(local_loss, op=dist.ReduceOp.AVG, group=self.tp_mesh.get_group()) # over all particles
                    #if iBatch < 2:
                    #    print(f"[Rank: {self.rank}]: Train Batch {iBatch} in epoch {self.epochs} has full_loss: {local_loss}\n")
                    total_loss += local_loss
                else:
                    #if iBatch < 2:
                    #    print(f"[Rank: {self.rank}]: Train Batch {iBatch} in epoch {self.epochs} has full_loss: {loss.detach()}\n")
                    total_loss += loss.detach()
                
                #if iBatch < 2:
                #    print(f"[Rank: {self.rank}]: Train Batch {iBatch} in epoch {self.epochs} has loss: {total_loss}\n")
                if self.enable_profile:
                    nvtx.range_pop() # end loss
           
            if self.benchmark and iBatch % 10 == 0:
                allocated = torch.cuda.memory_allocated() / (1024 ** 2)  # MB
                reserved = torch.cuda.memory_reserved() / (1024 ** 2)    # MB
                fwd_peak_mem.append(allocated)
                fwd_reserv_mem.append(reserved)

            # Backward
            if self.enable_profile:
                nvtx.range_push("backward")
            self.scaler.scale(loss).backward()
            if self.enable_profile:
                nvtx.range_pop()  # end backward

            # if self.TP_enabled:
            #     # allreduce tp gradients
            #     for param in model.parameters():
            #         if param.grad is not None:
            #             dist.all_reduce(param.grad, group=self.tp_mesh.get_group())
            #             param.grad /= self.tp_size

            
            # Optimizer
            if self.enable_profile:
                nvtx.range_push("optimizer_step")
            if (iBatch+1) % self.accum_steps == 0:
                optimizer_step(self.scaler, optimizer)
            if self.enable_profile:
                nvtx.range_pop() # end optimizer

            if self.debug:
                grads_debug = clone_grads(model)
                param_after = clone_state_dict(model)
                torch.save(
                    {
                        "input": inp.detach().cpu(),
                        "target": ref.detach().cpu(),
                        "output": pred.detach().cpu(),
                        "loss": loss.detach().cpu(),
                        "params_before": param_before,
                        "grads": grads_debug,
                        "params_after": param_after,
                }, self.fullPath('debugger.pt')
            )

            if self.benchmark and iBatch % 10 == 0:
                allocated = torch.cuda.memory_allocated() / (1024 ** 2)  # MB
                reserved = torch.cuda.memory_reserved() / (1024 ** 2)    # MB
                bwd_peak_mem.append(allocated)
                bwd_reserv_mem.append(reserved)

            if self.enable_profile:
                if self.profiler_type == "torch":
                    self.profiler.step()

            grads = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
            grad_norm = grads.norm()
            gradsEpoch += grad_norm
            if (iBatch+1) % self.accum_steps == 0:
                optimizer.zero_grad()

            if self.USE_TENSORBOARD:
                self.writer.add_scalar("Gradients/Norm", grad_norm,iBatch)

            # print_rank0(f" At [{iBatch*batchSize + len(inp)}/{nSamples:>5d}] loss: {loss.item():>7f} (id: {idLoss:>7f}) -- lr: {optimizer.param_groups[0]['lr']}")
            
        if self.USE_TENSORBOARD:
            self.writer.add_scalar("LearningRate", optimizer.param_groups[0]['lr'], self.epochs)

        scheduler_step(scheduler)
        avg_loss = total_loss / nBatches
        end_epoch_time = time.perf_counter()

        if self.DDP_enabled:
            if self.enable_profile:
                nvtx.range_push(f"TrainEpoch_{self.epochs}_DDPLoss")
            # Obtain the global average loss.
            dist.all_reduce(avg_loss, 
                            op=dist.ReduceOp.AVG, 
                            group=self.dp_group)
            if self.enable_profile:
                nvtx.range_pop()  # end ddploss
        
        train_loss = avg_loss.item()  # loss per gpu
        self.losses["model"]["train"] = train_loss
        self.gradientNormEpoch = gradsEpoch / nBatches
        if self.dataClass == 'pic':
            print_rank0(f"Train Epoch {self.epochs}: AvgLoss={train_loss:.4e} -- lr: {optimizer.param_groups[0]['lr']}\n")
        else:
            print_rank0(f"Train Epoch {self.epochs}: AvgLoss={train_loss:.4e} (id: {idLoss:>7f}) -- lr: {optimizer.param_groups[0]['lr']}\n")

        if self.benchmark:
            print_rank0(f"CUDA Memory for Fwd Pass - Allocated per Epoch: {mean(fwd_peak_mem):.2f} MB")
            print_rank0(f"CUDA Memory for Fwd Pass - Reserved per Epoch: {mean(fwd_reserv_mem):.2f} MB")
            print_rank0(f"CUDA Memory for Bwd Pass - Allocated per Epoch: {mean(bwd_peak_mem):.2f} MB")
            print_rank0(f"CUDA Memory for Bwd Pass - Reserved per Epoch: {mean(bwd_reserv_mem):.2f} MB")
            print_rank0(f"Estimate Activations Memory per Epoch: {mean(fwd_peak_mem)-mean(bwd_peak_mem):.2f} MB")  

        if self.enable_profile:
            if self.profiler_type == "torch":
                self.profiler.stop()
            nvtx.range_pop() # end epoch

        print_rank0(
                f"Train Epoch {self.epochs} time [min]: {(end_epoch_time - start_epoch_time) / 60.0}")
        if self.benchmark:
            print_rank0(
                    f"Total TFLOPs per epoch = {total_flops * nBatches / (end_epoch_time - start_epoch_time) / 1e12}"
                )

    def valid(self):
        model = self.model.eval()
        nBatches = len(self.valLoader)
        total_loss = 0.0
        relative_error = 0.0
        #median_error = torch.zeros(len(self.valLoader.dataset))
        local_errors = torch.zeros(nBatches)
        data_iter = iter(self.valLoader)

        if self.dataClass == 'rbc':
           idLoss = self.losses['id']['valid']
        else:
            idLoss = 0.0 # not relevant

        if self.use_domain_sampling and not self.data_config['pad_to_fullGrid']:  # only for RBC2D
            # [nBatches=nPatch_per_sample, batchSize=nSamples/nBatches, channel, nX, ny]
            inp_list, out_list = next(data_iter)
            nBatches = len(inp_list)

        with torch.no_grad():
            for iBatch in range(nBatches):
                if self.enable_profile:
                    nvtx.range_push("forward+loss")

                if self.use_domain_sampling and not self.data_config['pad_to_fullGrid']:
                    data = (inp_list[iBatch], out_list[iBatch])
                else:
                    data = next(data_iter)
                    
                if self.dataClass == 'pic':
                    # sharding particles across tp ranks
                    inp = data[0].to(self.device)
                    ref = data[1].to(self.device)
                    # dim = inp.shape[1]
                    # pos_min = torch.amin(inp, dim=(0,2))
                    # pos_max = torch.amax(inp, dim=(0,2))
                    # if self.TP_enabled:
                    #     tp_group = self.tp_mesh.get_group()
                    #     dist.all_reduce(pos_min, op=dist.ReduceOp.MIN, group=tp_group)
                    #     dist.all_reduce(pos_max, op=dist.ReduceOp.MAX, group=tp_group)
                    #     print(f'[Rank {self.rank}]: start_idx={start}, end_idx={end}')
                    # x_pos_min, x_pos_max = pos_min[0], pos_max[0]
                    # y_pos_min, y_pos_max = (pos_min[1], pos_max[1]) if dim > 1 else (None, None)
                    # z_pos_min, z_pos_max = (pos_min[2], pos_max[2]) if dim > 2 else (None, None)
                else:
                    inp = data[0][..., ::self.xStep, ::self.yStep].to(self.device)
                    ref = data[1][..., ::self.xStep, ::self.yStep].to(self.device)

                pred = model(inp)
                local_loss = self.lossFunction(pred,ref)
                error_nr = torch.mean(torch.abs(ref.flatten(start_dim=1) - pred.flatten(start_dim=1)))
                error_dr = torch.mean(torch.abs(ref.flatten(start_dim=1)))
                # local_errors[iBatch] = error.detach()
                if self.TP_enabled:
                    # only for logging 
                    loss_tensor = local_loss.detach()
                    #if iBatch < 2:
                    #    print(f"[Rank: {self.rank}]: Val Batch {iBatch} in epoch {self.epochs} has tp_loss: {local_loss}\n")
                    dist.all_reduce(loss_tensor, 
                                    op=dist.ReduceOp.AVG,
                                    group=self.tp_mesh.get_group()) # over all particles
                    #if iBatch < 2:
                    #    print(f"[Rank: {self.rank}]: Val Batch {iBatch} in epoch {self.epochs} has full_loss: {loss_tensor}\n")
                    total_loss += loss_tensor

                    error_tensor_nr = error_nr.detach().clone()
                    error_tensor_dr = error_dr.detach().clone()
                    dist.all_reduce(error_tensor_nr,
                                    op=dist.ReduceOp.AVG,
                                    group=self.tp_mesh.get_group())  # over all particles
                    dist.all_reduce(error_tensor_dr,
                                    op=dist.ReduceOp.AVG,
                                    group=self.tp_mesh.get_group())  # over all particles
                    local_errors[iBatch] = (error_tensor_nr / error_tensor_dr) * 100
                
                else:
                    #if iBatch < 2:
                    #    print(f"[Rank: {self.rank}]: Val Batch {iBatch} in epoch {self.epochs} has full_loss: {local_loss.detach()}\n")
                    total_loss += local_loss.detach()
                    local_errors[iBatch] = (error_nr / error_dr) * 100
                    
                #if iBatch < 2:
                #    print(f"[Rank: {self.rank}]: Val Batch {iBatch} in epoch {self.epochs} has loss: {total_loss}\n")
       
                relative_error += local_errors[iBatch]
                if self.enable_profile:
                    nvtx.range_pop() # end forward

        avg_loss = total_loss/nBatches
        relative_error = relative_error / nBatches
        if self.DDP_enabled:
            if self.enable_profile:
                nvtx.range_push(f"ValEpoch_{self.epochs}_DDPLoss")
            # Obtain the global average loss.
            dist.all_reduce(avg_loss, 
                        op=dist.ReduceOp.AVG, 
                        group=self.dp_group)
            relative_error = relative_error.to(self.device)
            dist.all_reduce(relative_error,
                            op=dist.ReduceOp.AVG, 
                            group=self.dp_group)
            local_errors = local_errors.to(self.device)
            out = torch.zeros(self.effective_dp_size * local_errors.numel(),
                              device=local_errors.device,
                              dtype=local_errors.dtype)
            dist.all_gather_into_tensor(out, local_errors, group=self.dp_group)
            median_error = out.median().item()
            if self.enable_profile:
                nvtx.range_pop() # end ddploss
        else:
            median_error = local_errors.median().item()
      
        val_loss = avg_loss.item() # loss per gpu
        val_error = relative_error.item()
        self.losses["model"]["valid"] = val_loss
        if self.dataClass == 'pic':
            print_rank0(f"Validation Epoch {self.epochs}: AvgLoss={val_loss:.4e} TestError={val_error:.2f}% MedianTestError={median_error:.4f}\n")
        else:
            print_rank0(f"Validation Epoch {self.epochs}: AvgLoss={val_loss:.4e} (id: {idLoss:>7f})\n")

    def learn(self, nEpoch, save_interval=100):
        self.epochs += 1
        start_epoch = self.epochs
        end_epoch = start_epoch + nEpoch

        # benchmark metrics
        if self.benchmark:
            epoch_time = []
            compute_time = []
            train_time = []
            monitor_time = []
            checkpoint_time = []
            mode_name = "Compiled" if self.compile else "Eager"

        # torch.compile
        if self.compile:
            print_rank0(f"Compiling training function with mode={self.compile_mode}...")
            try:
                train_fn = torch.compile(self.train, mode=self.compile_mode)
            except Exception as e:
                print_rank0(f"[WARN] torch.compile failed, falling back to eager mode: {e}")
                train_fn = self.train
        else:
            train_fn = self.train

        for i in range(start_epoch, end_epoch):
            print_rank0(f"\nEpoch {i}")

            if self.train_sampler is not None: 
                self.train_sampler.set_epoch(i)
            if self.val_sampler is not None:
                self.val_sampler.set_epoch(i)

            t0_epoch = time.perf_counter()
            # start profiling only from 3 iteration
            if i == 3 and self.enable_profile and self.profiler_type == "nsys":
                print_rank0("NSYS Profiling Started...")
                torch.cuda.cudart().cudaProfilerStart()

            # --------------------------------------------------------- 
            # GPU training timer
            # ---------------------------------------------------------
            train_start = torch.cuda.Event(enable_timing=True) 
            train_end = torch.cuda.Event(enable_timing=True)
            
            train_start.record()
            train_fn()
            train_end.record()
            train_end.synchronize()

            t_train = train_start.elapsed_time(train_end) / 1000.0  # time in sec

            if self.benchmark:
                print_rank0(f"{mode_name} train time (epoch {i}): {t_train:.4f}s")

            # ---------------------------------------------------------
            # GPU validation timer
            # --------------------------------------------------------- 
            valid_start = torch.cuda.Event(enable_timing=True) 
            valid_end = torch.cuda.Event(enable_timing=True) 

            valid_start.record() 
            self.valid()
            valid_end.record() 
            valid_end.synchronize() 

            t_valid = valid_start.elapsed_time(valid_end) / 1000.0 # time in sec
            t_comp = t_train + t_valid
            self.tCompEpoch = t_comp

            t0_monit = time.perf_counter()
            self.monitor()
            t_monit = time.perf_counter() - t0_monit

            if i % save_interval == 0 or i == end_epoch-1 :
                if self.enable_profile:
                    nvtx.range_push("checkpointing")

                t0_save = time.perf_counter()
                self.save(f'model_epoch{i}.pt')
                t_save = time.perf_counter() - t0_save

                if self.enable_profile:
                    nvtx.range_pop()  # end checkpoint

                if self.benchmark:
                    checkpoint_time.append(t_save)

                print_rank0(f" --- End of epoch {self.epochs} (tComp: {t_comp:1.2e}s, tMonit: {t_monit:1.2e}s tSave: {t_save:1.2e}s) ---")

            t_epoch = time.perf_counter() - t0_epoch

            if self.benchmark and i > 1:
                epoch_time.append(t_epoch)
                compute_time.append(t_comp)
                train_time.append(t_train)
                monitor_time.append(t_monit)

            self.epochs += 1
            if i == 5 and self.enable_profile and self.profiler_type == "nsys":
                torch.cuda.cudart().cudaProfilerStop()
                print_rank0("NSYS Profiling Ended...")

        print_rank0("Done Training!")
        

        if self.benchmark and len(epoch_time) > 0:
            num_epochs = len(epoch_time)
            total_epoch_time = sum(epoch_time)
            total_train_time = sum(train_time)
            total_compute_time = sum(compute_time)
            total_monitor_time = sum(monitor_time)
            total_checkpoint_time = sum(checkpoint_time)
            total_samples = num_epochs * (len(self.trainLoader.dataset) + len(self.valLoader.dataset))
            total_train_samples = num_epochs * len(self.trainLoader.dataset)
            samples_per_sec_train = int(total_train_samples/total_train_time)
            samples_per_sec = int(total_samples/total_compute_time)

            data = {
                "Metric": ["NumEpochs", "TotalEpochTime (s)",
                            "TotalMonitorTime (s)", "TotalCheckpointTime (s)",
                            "TotalComputeTime (s)","TotalTrainTime (s)",
                            "TotalTrainTimesteps",
                            "TotalTimesteps", "TrainTimesteps/s",
                            "Timesteps/s"],
                "Value": [  round(num_epochs,0),
                            round(total_epoch_time, 3),
                            round(total_monitor_time, 3),
                            round(total_checkpoint_time, 3),
                            round(total_compute_time, 3),
                            round(total_train_time, 3),
                            round(total_train_samples, 0),
                            round(total_samples, 0),
                            round(samples_per_sec_train, 0),
                            round(samples_per_sec, 0)],
                }

            print_rank0("\n=== Benchmark Summary ===")
            for metric, value in zip(data["Metric"], data["Value"]):
                print_rank0(f"{metric}: {value}")
            print_rank0("==========================\n")

    def monitor(self):
        if self.USE_TENSORBOARD and self.rank == 0:
            self.writer.add_scalars("Losses", {
                "Train": self.losses["model"]["train"],
                "Valid": self.losses["model"]["valid"]
            }, self.epochs)
            if self.dataClass == 'rbc':
                self.writer.add_scalars('IdLoss',{
                    "Train_id": self.losses["id"]["train"],
                    "Valid_id": self.losses["id"]["valid"]
                }, self.epochs)
            self.writer.add_scalar("Gradients/NormEpoch", self.gradientNormEpoch, self.epochs)
            self.writer.flush()

        if self.LOSSES_FILE and self.rank == 0:
            with open(self.fullPath(self.LOSSES_FILE), "a") as f:
                line = "{epochs}\t{train:1.18f}\t{valid:1.18f}\t{gradNorm:1.18f}\t{tComp}\n"
                format_dict = {
                    "epochs": self.epochs,
                    "train": self.losses["model"]["train"],
                    "valid": self.losses["model"]["valid"],
                    "gradNorm": self.gradientNormEpoch,
                    "tComp": self.tCompEpoch
                }

                if self.dataClass == "rbc":
                    if self.epochs == 1:
                        f.write("Epochs\t\tTrainLoss\t\tValidLoss\t\tTrainIdLoss\t\tValidIdLoss\t\tGradNorm\t\tComputeTime\n")
                    line = "{epochs}\t{train:1.18f}\t{valid:1.18f}\t{train_id:1.18f}\t{valid_id:1.18f}\t{gradNorm:1.18f}\t{tComp}\n"
                    format_dict.update({
                        "train_id": self.losses["id"]["train"],
                        "valid_id": self.losses["id"]["valid"]
                    })
                else:
                    if self.epochs == 1:
                        f.write("Epochs\t\tTrainLoss\t\tValidLoss\t\tGradNorm\t\tComputeTime\n")

                f.write(line.format(**format_dict))

    def save(self, filename):
        path = self.fullPath(filename)
        checkpoint = {
            "model": self.modelConfig,
            "model_state_dict": self.model.state_dict(),
            "outType": self.outType,
            "outScaling": self.outScaling,
            "epochs": self.epochs,
            "losses": self.losses["model"],
            "optim": self.optim,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "lr_scheduler": self.scheduler_name,
            "lr_scheduler_state_dict": self.lr_scheduler.state_dict(),
            }


        if self.rank == 0:
            torch.save(checkpoint, path)

    def load(self, filename, modelOnly=False, evalConfig=None):
        if self.DDP_enabled:
            map_location = {f'cuda:0': f'{self.device}'}
        else:
            map_location = self.device

        path = self.fullPath(filename)

        if self.DDP_enabled:
            if self.rank == 0:
                full_checkpoint = torch.load(path, map_location=map_location, weights_only=False)
                if modelOnly: # the checkpoint has parameters used in inference in model_state_dict, and the optimizer state in optimizer_state_dict is never used during inference
                    checkpoint = {
                        'model': full_checkpoint['model'],
                        'model_state_dict': full_checkpoint['model_state_dict'],
                        'outType': full_checkpoint['outType'],
                        'outScaling': full_checkpoint['outScaling'],
                        'epochs': full_checkpoint.get('epochs'),
                        'losses': full_checkpoint.get('losses'),
                    }
                    del full_checkpoint   # drops the parts unused for inference
                else:
                    checkpoint = full_checkpoint
            else:
                checkpoint = None
            obj_list = [checkpoint]
            dist.broadcast_object_list(obj_list, src=0, device=self.device)
            checkpoint = obj_list[0]
        else:
            checkpoint = torch.load(path, map_location=map_location, weights_only=False)

        if hasattr(self, "modelConfig") and self.modelConfig != checkpoint['model']:
            for key, value in self.modelConfig.items():
                if key not in checkpoint['model']:
                    checkpoint['model'][key] = value
            print_rank0("WARNING : different model settings in config file,"
                    " overwriting with config from checkpoint ...")

        if evalConfig is not None:
            checkpoint['model'].update({
                            k: v for k, v in evalConfig.items()
                            if k in checkpoint['model']
                        })
            print_rank0("WARNING : different model settings in eval config file,"
                            " overwriting with eval config from checkpoint ...")

        print_rank0(f"Model: {checkpoint['model']}")
        state_dict = checkpoint['model_state_dict']

        # creating new OrderedDict for model trained without DDP but used now with DDP
        # or model trained using DPP but used now without DDP
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            if self.DDP_enabled:
                name = k if k.startswith('module.') else 'module.' + k
            else:
                name = k[7:] if k.startswith('module.') else k
            if torch.is_complex(v):
                new_state_dict[name] = torch.view_as_real(v)
            else:
                new_state_dict[name] = v

        self.setupModel(checkpoint['model'])
        self.model.load_state_dict(new_state_dict)
        self.outType = checkpoint["outType"]
        self.outScaling = checkpoint["outScaling"]
        self.epochs = checkpoint.get("epochs")

        try:
            self.losses['model'] = checkpoint['losses']
        except AttributeError:
            self.losses = {"model": checkpoint['losses']}

        if not modelOnly:
            self.setupOptimizer({"name": checkpoint['optim']})
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

            # Move optimizer state tensors to correct device
            for state in self.optimizer.state.values():
                for k, v in state.items():
                    if isinstance(v, torch.Tensor):
                        state[k] = v.to(self.device)

            self.setupLRScheduler({"scheduler": checkpoint['lr_scheduler']}.update(checkpoint['lr_scheduler_state_dict']))
            self.lr_scheduler.load_state_dict(checkpoint["lr_scheduler_state_dict"])

        # waiting for all ranks to load checkpoint
        if self.DDP_enabled:
            dist.barrier()

    @classmethod
    def fullPath(cls, path):
        if cls.TRAIN_DIR:
            os.makedirs(cls.TRAIN_DIR, exist_ok=True)
            return str(Path(cls.TRAIN_DIR) / path)
        return path


    # -------------------------------------------------------------------------
    # Inference method
    # -------------------------------------------------------------------------
    def __call__(self, u0, nEval=1):
        set_tf32(self.tf32)
        model = self.model.eval()

        if self.device == 'cpu':
            inpt = torch.tensor(u0, device=self.device, dtype=torch.get_default_dtype())
        else:
            import cupy as cp
            inpt = torch.from_dlpack(u0.toDlpack()).to(dtype=self.model_dtype) # This uses DLpack, zero-copy, instead of using torch.tensor() 
                                                                                    # which on a CuPy array calls .get(), so its GPU to CPU back to GPU

        with torch.no_grad():
            for _ in range(nEval):
                outp = model(inpt)
                if self.outType == "update":
                    outp /= self.outScaling
                    outp += inpt
                inpt = outp

        
        if outp.is_cuda:
            u1 = cp.from_dlpack(outp.detach())
        else:
            u1 = outp.cpu().detach().numpy()
        return u1

    def field(self, x_t):
        self.model.eval()
        return self.model(x_t[None, None, :]).squeeze()
        #return x_t
        #return self.model(x_t).squeeze()
