

import setproctitle

from common_ml.tagging.run_helpers import catch_errors, get_params, run_default

from logo.logo_model import LogoRecognition
from config import config
        
if __name__ == '__main__':
    setproctitle.setproctitle('model-logo')

    catch_errors()

    model = LogoRecognition(config["storage"]["weights"])

    run_default(model)