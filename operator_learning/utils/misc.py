import yaml
import torch
import torch.distributed as dist
from torch.utils.flop_counter import FlopCounterMode
from configmypy import Bunch
import opt_einsum
import unicodedata
import re, os, platform

def readConfig(config):
    """
    Safe read config based on yaml
    """
    with open(config, "r") as f:
        conf = yaml.safe_load(f)
    return Bunch(conf)

def format_complexTensor(weight):
    """
    Convert complex to real for torch DDP with 
    NCCL communication
    """
    if weight.is_complex():
        R = torch.view_as_real(weight)
    else:
        R  = weight
    return R

def deformat_complexTensor(weight):  
    """
    Convert real to complex 
    """
    if weight.is_complex():
        R = weight
    else:
        R  = torch.view_as_complex(weight)
    return R

@torch._dynamo.disable
def print_rank0(message):
    """
    If distributed training is initiliazed, print only on rank 0
    """
    if dist.is_initialized():
        if dist.get_rank() == 0:
            print(message, flush=True)
    else:
        master_addr = os.environ.get("MASTER_ADDR")
        rank = int(os.environ.get("RANK", 0))
        if rank == 0:
            if master_addr is None:
                print(message, flush=True)
            else:
                master_node_name = master_addr.split(".")[0]
                if platform.node() == master_node_name:
                    print(message, flush=True)
        
@torch._dynamo.disable
def einsum_complexhalf(eq, *args):
    """
    Compute einsum for complex half tensors
    since torch.einsum is not supported for
    torch.complex32 (torch.float16, torch.float16)
    """
    
    input_output = eq.split('->')
    input_label = input_output[0].split(',')
    tensors = dict(zip(input_label, args))

    # view_as_real: [..., 2] in torch.float16
    for label, input in tensors.items():
        if input.is_conj():
            input = input.resolve_conj()
        input = torch.view_as_real(input)
        if input.dtype != torch.float16:
            input = input.half()
        tensors[label] = input

    if len(input_label) == 2:
        new_eqn = input_label[0] + "l," + input_label[1]+ "m->lm" + input_output[1]
        inp_tensors = [*tensors.values()]
        m = torch.einsum(new_eqn, inp_tensors[0], inp_tensors[1])
        # m[0,0] = Re(a) * Re(b), m[0,1] = Re(a) * Im(b)
        # m[1,0] = Im(a) * Re(b), m[1,1] = Im(a) * Im(b)
        # (a_r + i a_i)(b_r + i b_i) = (a_r*b_r - a_i*b_i) + i(a_i*b_r + a_r*b_i)
        output = torch.stack(
                [m[0, 0, ...] - m[1, 1, ...],
                 m[1, 0, ...] + m[0, 1, ...]],dim = -1
                )
        return torch.view_as_complex(output)

    else:
        # find the optimal path using opt_einsum
        _, path_info = opt_einsum.contract_path(eq, *args)
        partial_eqns = [contraction_info[2] for contraction_info in path_info.contraction_list]
        for peq in partial_eqns:
            # get new input labels from optimized equation
            inp_label, out_label = peq.split('->')
            inp_label = inp_label.split(',')
            in_tensors = [tensors[label] for label in inp_label]

            # add new dimensions for view_as_real
            new_eqn = inp_label[0] + "l," + inp_label[1] + "m->lm" + out_label
            m = torch.einsum(new_eqn, *in_tensors)
            output = torch.stack(
                [m[0, 0, ...] - m[1, 1, ...],
                 m[1, 0, ...] + m[0, 1, ...]],dim = -1
                )
            tensors[out_label] = output

        return torch.view_as_complex(tensors[input_output[1]])

class NoScale:
    """
    Dummy function when not using
    torch.amp.GradScaler for mixed 
    precision
    """
    def scale(self, loss):
        return loss
    def step(self, optimizer):
        optimizer.step()
    def update(self):
        pass

def compile_timing(func):
    """
    Function to return timing in seconds
    and result of running func.
    """
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    result = func()
    end.record()
    torch.cuda.synchronize()
    return result, start.elapsed_time(end) / 1000

@torch._dynamo.disable
def optimizer_step(scaler, optimizer):
    scaler.step(optimizer)
    scaler.update()

@torch._dynamo.disable
def scheduler_step(scheduler):
    scheduler.step()

def dtype_debug_hook(module, input, output):
    # Get input dtypes
    input_dtypes = [i.dtype if isinstance(i, torch.Tensor) else type(i) for i in input]
    output_dtype = output.dtype if isinstance(output, torch.Tensor) else type(output)
    
    print(f"[Hook] {module.__class__.__name__}")
    print(f"  ├─ input dtypes: {input_dtypes}")
    print(f"  ├─ output dtype: {output_dtype}")
    print(f"  └─ device: {output.device if isinstance(output, torch.Tensor) else 'N/A'}\n")

def register_dtype_hooks(model):
    hooks = []
    for _, module in model.named_modules():
        # Skip the top-level model container itself
        if len(list(module.children())) == 0:
            hook = module.register_forward_hook(dtype_debug_hook)
            hooks.append(hook)
    return hooks

def set_tf32(enabled: bool) -> bool:
    """
    Switch TF32 matrix multiplications and convolutions on or off on GPUs that
    support them (compute capability >= 8.0: A100, H100, GH200, ...).
    Returns whether TF32 is now enabled.
    """
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(torch.cuda.current_device())
    on = bool(enabled) and major >= 8
    torch.set_float32_matmul_precision("high" if on else "highest")
    torch.backends.cuda.matmul.allow_tf32 = on
    torch.backends.cudnn.allow_tf32 = on
    return on

def enable_tf32_only_on_a100():
    """
    Function to switch on TF32 on A100
    """
    if not torch.cuda.is_available():
        print_rank0("No CUDA device found.")
        return

    device = torch.cuda.current_device()
    name = torch.cuda.get_device_name(device)
    major, minor = torch.cuda.get_device_capability(device)

    # A100 = compute capability 8.0
    is_a100 = (major == 8 and minor == 0) or ("A100" in name)

    if is_a100:
        torch.set_float32_matmul_precision("high")  # Enable TF32 matmul
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        #print_rank0(f"TF32 enabled on A100: {name}")
    else:
        print_rank0(f"Not an A100 → TF32 NOT enabled: {name}")

def slugify(value, allow_unicode=False):
    """
    Taken from https://github.com/django/django/blob/master/django/utils/text.py
    Convert to ASCII if 'allow_unicode' is False. Convert spaces or repeated
    dashes to single dashes. Remove characters that aren't alphanumerics,
    underscores, or hyphens. Convert to lowercase. Also strip leading and
    trailing whitespace, dashes, and underscores.
    """
    value = str(value)
    if allow_unicode:
        value = unicodedata.normalize('NFKC', value)
    else:
        value = unicodedata.normalize('NFKD', value).encode('ascii', 'ignore').decode('ascii')
    value = re.sub(r'[^\w\s-]', '', value.lower())
    return re.sub(r'[-\s]  ', '-', value).strip('-_')
 
def count_flops(
    model: torch.nn.Module,
    x: torch.tensor,
    y: torch.tensor,
    loss_fn: callable,
    device: torch.device,
    dtp_group: dist.ProcessGroup,
    ddp_enabled: bool
):
    """
    Count floating point operations [TFLOP] in forward and backward pass of the model.

    FLOPs are accumulated over the entire distributed group
    """
    x, y = x.to(device), y.to(device)
    with FlopCounterMode(
        display=False
    ) as flop_counter:  # display=True breaks down by op
            pred = model(x)

    forward_flops = torch.tensor(flop_counter.get_total_flops(), device=device)
    if ddp_enabled:
        dist.all_reduce(forward_flops, group=dtp_group)

    with FlopCounterMode(
        display=False
    ) as flop_counter:  # display=True breaks down by op
        loss = loss_fn(pred, y)
        loss.backward()

    backward_flops = torch.tensor(flop_counter.get_total_flops(), device=device)
    if ddp_enabled:
        dist.all_reduce(backward_flops, group=dtp_group)

    with FlopCounterMode(
        display=False
    ) as flop_counter:  # display=True breaks down by op
        pred = model(x)
        loss = loss_fn(pred, y)
        loss.backward()

    total_flops = torch.tensor(flop_counter.get_total_flops(), device=device)
    if ddp_enabled:
        dist.all_reduce(total_flops, group=dtp_group)

    # if dist.get_rank(group=dtp_group) == 0:
    #     print(f"Forward flops per iteration is {forward_flops / 1e12} TFLOP")
    #     print(f"Backward flops per iteration is {backward_flops / 1e12} TFLOP")
    #     print(
    #         f"Total forward-backward flops per iteration is {total_flops / 1e12} TFLOP"
    #     )

    return forward_flops, backward_flops, total_flops


def _dump_tensor(name, t, log_dir="./debug_logs"):
    rank = dist.get_rank() if dist.is_initialized() else 0
    os.makedirs(log_dir, exist_ok=True)
    path = os.path.join(
        log_dir,
        f"rank{rank}_{name}.pt"
    )
    torch.save(t.detach().cpu(), path)

def clone_state_dict(model):
    return {
        name: p.detach().cpu().clone()
        for name, p in model.named_parameters()
    }

def clone_grads(model):
    grads = {}
    for name, p in model.named_parameters():
        if p.grad is None:
            grads[name] = None
        else:
            grads[name] = p.grad.detach().cpu().clone()
    return grads

class ContiguousGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, grad):
        return grad.contiguous()
