import requests
import os
import time
import random
from dotenv import load_dotenv
load_dotenv()


ACCESS_KEY = os.getenv("ACCESS_KEY")
queries = [
    "dirt pathway with crops on both sides"
]

used_queries = open("used_queries.csv", "a")

for qs in queries:
    used_queries.write(qs + ", ")

used_queries.close()

REQUESTS_REMAINING = 50
num_pages_per_query = 25  
images_per_page = 30  # max allowed by Unsplash API
download_folder = "unsplash_images"
os.makedirs(download_folder, exist_ok=True)

requests_to_be_made = num_pages_per_query * len(queries)
print("Requests to be made: ", requests_to_be_made)  #for debugging

if requests_to_be_made > REQUESTS_REMAINING:
    print(f"ERROR: Too many requests! You need {requests_to_be_made}, but only {REQUESTS_REMAINING} are available. Reduce queries or pages.")
else:
    for query in queries:
        for page in range(1, num_pages_per_query + 1):
            url = f"https://api.unsplash.com/search/photos?query={query}&per_page={images_per_page}&page={page}"
            headers = {"Authorization": f"Client-ID {ACCESS_KEY}"}

            try:
                response = requests.get(url, headers=headers)
                data = response.json()

                for photo in data.get('results', []):
                    image_url = photo['urls']['raw']  # or 'full' or 'regular' 
                    image_id = photo['id']
                    image_path = os.path.join(download_folder, f"{image_id}.jpg")

                    # Download image
                    img_data = requests.get(image_url).content
                    with open(image_path, "wb") as img_file:
                        img_file.write(img_data)

                    print(f"Downloaded {image_id}.jpg")

                time.sleep(random.uniform(0.5, 1.5))  # sleep to be nice

            except Exception as e:
                print(f"Error downloading page {page} for query '{query}': {e}")

    print("Download complete!")
