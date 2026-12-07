"""Load the pre-compiled AscendC payload.

Importing ``blockrt_ops.so`` runs the ``MK_DEFINE_OP`` static initializers that
publish the compiled C++ operator definitions to the graph runtime. A missing
payload is tolerated so capture can fall back to the SDK operators.
"""

import importlib.machinery
import importlib.util
import logging

logger = logging.getLogger(__name__)


def _load():
    try:
        from sgl_npu_mega.paths import (  # pylint: disable=import-outside-toplevel
            blockrt_ops_so,
            ensure_operator_home,
        )

        ensure_operator_home()
        path = str(blockrt_ops_so())
        loader = importlib.machinery.ExtensionFileLoader("blockrt_ops", path)
        spec = importlib.util.spec_from_loader("blockrt_ops", loader)
        module = importlib.util.module_from_spec(spec)
        loader.exec_module(module)
        return module
    except Exception as error:  # pylint: disable=broad-exception-caught
        logger.warning("AscendC operator payload unavailable: %s", error)
        return None


BLOCKRT_OPS = _load()
