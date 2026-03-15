1. Create a temporary directory on the server and collect the following files in
   it.
   ```
   * Dockerfile
   * Makefile
   * transcribe.py
   * all audio files to be transcribed
   ```
1. Build the transcriber image.
   ```
   ➜ make build-image
         # The image will be called "alpha" as that's the name that has been set
         # in the Makefile, and will be about 7GB in size
   ```
1. Do the steps in the box below for each audio file to be transcribed.
   ```
   * Open the Makefile and set the variable `INPUT_FILE_NAME` at the top to the
     name of the audio file to be transcribed.
   * Execute `make run`
   ```
1. Download all the generated transcripts.
1. Remove the image.
   ```
   ➜ make cleanup
   ```
1. Delete the temporary directory.
