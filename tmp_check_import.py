import importlib, sys
try:
    m = importlib.import_module('veco_ai.veco_diarization')
    print('IMPORT_OK', getattr(m, '__file__', str(m)))
except Exception as e:
    print('IMPORT_ERROR', e)
    import traceback; traceback.print_exc()
    sys.exit(2)
