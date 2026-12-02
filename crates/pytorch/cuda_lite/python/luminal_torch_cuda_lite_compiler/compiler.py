"""Configurable CUDA-lite compiler for torch.compile."""

from dataclasses import dataclass

from .aot import CudaAOTBackend


@dataclass(frozen=True)
class Compiler:
    """Pass an instance as ``torch.compile(..., backend=compiler)``.

    Compiles through AOTAutograd with options fixed at construction. Memory
    limits are bytes; None selects the CUDA runtime's device budget. Each
    compiled AOT graph logs one line, and the search its progress, under
    ``TORCH_LOGS=luminal``. One compiler can compile multiple graphs.
    """

    search_iterations: int = 1
    device_budget_bytes: int | None = None
    max_intermediate_bytes: int | None = None

    def __post_init__(self):
        if not isinstance(self.search_iterations, int) or self.search_iterations < 1:
            raise ValueError("search_iterations must be a positive integer")
        for name in ("device_budget_bytes", "max_intermediate_bytes"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, int) or value < 0):
                raise ValueError(f"{name} must be a nonnegative integer or None")
        object.__setattr__(
            self,
            "_backend",
            CudaAOTBackend(
                search_iterations=self.search_iterations,
                device_budget_bytes=self.device_budget_bytes,
                max_intermediate_bytes=self.max_intermediate_bytes,
            ),
        )

    def __call__(self, gm, example_inputs):
        return self._backend(gm, example_inputs)
