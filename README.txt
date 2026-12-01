This is what I used and how I did it

You need Python 3, FFmpeg, NumPy and Pillow:
(pip install numpy pillow)

Step 1.(not necessary)
I Made a quick low-quality test first:
python3 build_coarse_proof.py --movie "movie.mkv" --audio "song.mp3"

Step 2.
Then I made the full version:
python3 build_final.py --movie "movie.mkv" --audio "song.mp3" --output "finished.mp4"

The full script analyzes every frame using weighted red, green and blue values,
sorts the frames by average brightness, then samples that sorted list to match
the song length at 60 fps. It saves the brightness data so reruns are faster.

Use your own movie/audio files in the code whatever you wanna sort :D

Step 1 is completely optional it was just for testing