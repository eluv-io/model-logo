#!/bin/bash

set -e

SCRIPT_PATH="$(dirname "$(realpath "$0")")"
MODEL_PATH=$(yq -r .system_model_path $SCRIPT_PATH/config.yml)

cp -r $MODEL_PATH $SCRIPT_PATH/weights
rsync --progress --update --times --recursive --links --delete $MODEL_PATH $SCRIPT_PATH/weights/

exec buildscripts/build_container.bash -t "logo:${IMAGE_TAG:-latest}" . -f Containerfile 
