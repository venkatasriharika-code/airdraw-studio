"""Launch AirDraw Studio with the Windows certificate store."""
from pathlib import Path
import os
import traceback

os.chdir(Path(__file__).resolve().parent)
try:
    import truststore
    truststore.inject_into_ssl()
    from airdraw.studio import run
    import sys
    run(start_camera="--camera" in sys.argv)
except Exception:
    Path('studio_startup_error.log').write_text(traceback.format_exc(), encoding='utf-8')
    raise
