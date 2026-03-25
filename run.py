

import setproctitle

from common_ml.tagging.run_helpers import catch_errors, get_params, run_default

from logo.logo_model import LogoRecognition
from config import config
        
if __name__ == '__main__':
    setproctitle.setproctitle('model-logo')

    catch_errors()

    params = get_params()

    model = LogoRecognition(config["storage"]["weights"], runtime_config=params)

    run_default(model, fps=params.fps, continue_on_error=params.continue_on_error)