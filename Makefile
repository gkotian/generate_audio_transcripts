# ---- Variables ---------------------------------------------------------------

IMAGE_NAME := alpha
INPUT_FILE_NAME := input_file

# Hugging Face token, needed by 'run-diarized' for speaker separation.
HF_TOKEN := hf_SecretTokenValue

MAKEFILE_DIR := $(patsubst %/,%,$(dir $(realpath $(firstword $(MAKEFILE_LIST)))))


# ---- Targets -----------------------------------------------------------------

## Builds the docker image used to run the application
build-image:
	@docker build \
		--tag ${IMAGE_NAME} \
		${MAKEFILE_DIR}

## Runs the application container
run: build-image
	@docker container run \
		--rm \
		--gpus=all \
		--mount "type=bind,source=${PWD},target=/data" \
		${IMAGE_NAME} \
		/data/${INPUT_FILE_NAME}

## Builds the image that also separates speakers
build-image-diarized:
	@docker build \
		--tag ${IMAGE_NAME}-diarized \
		--file ${MAKEFILE_DIR}/Dockerfile.diarized \
		${MAKEFILE_DIR}

## Transcribes with speaker labels (needs HF_TOKEN, see top of this file)
run-diarized: build-image-diarized
	@docker container run \
		--rm \
		--gpus=all \
		--env HF_TOKEN=${HF_TOKEN} \
		--mount "type=bind,source=${PWD},target=/data" \
		--mount "type=volume,source=${IMAGE_NAME}-models,target=/models" \
		${IMAGE_NAME}-diarized \
		/data/${INPUT_FILE_NAME}

## Removes the image
cleanup:
	@docker image rm ${IMAGE_NAME}

.PHONY: build-image \
	build-image-diarized \
	run \
	run-diarized \
	cleanup


# ---- Included files ----------------------------------------------------------

# Include 'extras.Makefile' to get additional convenience variables & targets.
# (The include statement is intentionally prefixed with a '-' so it doesn't
# throw an error if 'extras.Makefile' doesn't exist.)
-include ${HOME}/.config/gkotian/extras.Makefile
