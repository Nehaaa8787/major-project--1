
import torch
import time

print("================================")
print("GATEPROTONET GPU VERIFICATION")
print("================================")

print("PyTorch Version:", torch.__version__)
print("CUDA Available:", torch.cuda.is_available())

if torch.cuda.is_available():

    device = torch.device("cuda")

    print("GPU Name:", torch.cuda.get_device_name(0))
    print("GPU Memory:", round(
        torch.cuda.get_device_properties(0).total_memory / 1024**3, 2
    ), "GB")

    # Create tensors on GPU
    a = torch.randn(3000, 3000, device=device)
    b = torch.randn(3000, 3000, device=device)

    # GPU computation
    start = time.time()
    c = torch.matmul(a, b)
    torch.cuda.synchronize()
    end = time.time()

    print("Matrix multiplication completed!")
    print("Output shape:", c.shape)
    print("Execution time:", round(end - start, 4), "seconds")

    print("GPU Memory Allocated:",
          round(torch.cuda.memory_allocated() / 1024**3, 3), "GB")

    print("\nSUCCESS: GPU COMPUTATION WORKING!")

else:
    print("CUDA GPU NOT AVAILABLE")
