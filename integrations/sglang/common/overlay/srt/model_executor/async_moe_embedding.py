"""Read-only, mapped BF16 input table for the memory-constrained H100 EP4 profile."""


def map_input_table(model, logger):
    import torch
    from cuda.bindings import driver

    embedding = model.model.embed_tokens
    weight = embedding.weight
    if (
        embedding.tp_size != 1
        or weight.device.type != "cuda"
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
        or weight.ndim != 2
        or weight.shape[1] != 4096
        or weight.data_ptr() == model.lm_head.weight.data_ptr()
    ):
        raise ValueError("H100 EP4 needs an untied, contiguous, unsharded BF16 input embedding")
    construct = getattr(torch._C, "_construct_storage_from_data_pointer", None)
    if construct is None:
        raise RuntimeError("The H100 EP4 mapped input requires the reference PyTorch storage API")
    host = torch.empty_like(weight, device="cpu", pin_memory=True)
    host.copy_(weight.detach())
    error, pointer = driver.cuMemHostGetDevicePointer(host.data_ptr(), 0)
    if error != driver.CUresult.CUDA_SUCCESS or not int(pointer):
        raise RuntimeError(f"Cannot map the pinned input table on this CUDA device: {error}")
    storage = construct(int(pointer), weight.device, host.nbytes)
    view = torch.empty(0, device=weight.device, dtype=weight.dtype).set_(
        storage, 0, weight.size(), weight.stride()
    )
    # Exercise actual GPU reads before releasing the original allocation.
    for start in range(0, len(weight), 2048):
        ids = torch.arange(start, min(start + 2048, len(weight)), device=weight.device)
        if not torch.equal(torch.nn.functional.embedding(ids, view), weight[start : start + 2048]):
            raise RuntimeError(f"Mapped embedding verification failed at row block {start}")
    # The CUDA storage is non-owning. Keep its pinned owner alive with the model.
    embedding._async_moe_pinned_input = host
    weight.data = view
    torch.cuda.synchronize(weight.device)
    torch.cuda.empty_cache()
    logger.info("H100 EP4 mapped input verified rows=%d bytes=%d", len(weight), host.nbytes)
