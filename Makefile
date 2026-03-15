# ---- Variables ---------------------------------------------------------------

IMAGE_NAME := alpha
INPUT_FILE_NAME := input_file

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

## Removes the image
cleanup:
	@docker image rm ${IMAGE_NAME}

.PHONY: build-image \
	run \
	cleanup


# ---- Included files ----------------------------------------------------------

# Include 'extras.Makefile' to get additional convenience variables & targets.
# (The include statement is intentionally prefixed with a '-' so it doesn't
# throw an error if 'extras.Makefile' doesn't exist.)
-include ${HOME}/.config/gkotian/extras.Makefile
