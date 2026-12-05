import argparse
import torch


def select_inference_device(requested: str = "auto") -> torch.device:
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else requested)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print(f"Phase 4 inference: {device} {torch.cuda.get_device_name(device) if device.type == 'cuda' else ''}, float32", flush=True)
    return device


def phase4_device() -> torch.device:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    requested = parser.parse_args().device
    return select_inference_device(requested)
