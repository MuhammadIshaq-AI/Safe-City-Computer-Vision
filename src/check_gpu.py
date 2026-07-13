"""Quick environment sanity check: is the GPU actually visible to PyTorch?"""
import torch


def main() -> None:
    print(f"PyTorch version : {torch.__version__}")
    print(f"CUDA available  : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version    : {torch.version.cuda}")
        print(f"Device count    : {torch.cuda.device_count()}")
        print(f"Device name     : {torch.cuda.get_device_name(0)}")
        props = torch.cuda.get_device_properties(0)
        print(f"Total VRAM      : {props.total_memory / 1024**3:.1f} GB")
    else:
        print("WARNING: CUDA not available - the pipeline will run on CPU (slow).")


if __name__ == "__main__":
    main()
