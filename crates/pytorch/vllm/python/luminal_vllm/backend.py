"""The ``torch.compile`` backends vLLM compiles a whole model with.

In vLLM's whole-model modes (``CompilationMode.STOCK_TORCH_COMPILE`` and
``DYNAMO_TRACE_ONCE``) ``compilation_config.backend`` is a ``torch.compile``
backend, named by its qualified name. Each one here is a Luminal backend's
``Compiler``, which returns the graph as torch's ``SerializableCallable``, so
vLLM's ``aot_compile`` of the model saves and loads it.
"""


def reference(gm, example_inputs):
    """The reference (CPU) backend."""
    from luminal_torch_reference_compiler import Compiler

    return Compiler()(gm, example_inputs)
