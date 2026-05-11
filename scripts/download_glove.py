import os
import urllib.request
import zipfile
from tqdm import tqdm

class DownloadProgressBar(tqdm):
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)

def download_url(url, output_path):
    with DownloadProgressBar(unit='B', unit_scale=True,
                             miniters=1, desc=url.split('/')[-1]) as t:
        urllib.request.urlretrieve(url, filename=output_path, reporthook=t.update_to)

def main():
    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
    os.makedirs(data_dir, exist_ok=True)

    url = 'http://nlp.stanford.edu/data/glove.6B.zip'
    zip_path = os.path.join(data_dir, 'glove.6B.zip')
    glove_100d_path = os.path.join(data_dir, 'glove.6B.100d.txt')

    if os.path.exists(glove_100d_path):
        print(f"GloVe 100d file already exists at {glove_100d_path}")
        return

    print("Downloading GloVe embeddings (822 MB). This might take a while...")
    download_url(url, zip_path)

    print("Extracting GloVe embeddings...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        # We only need the 100d version to save space if desired, but zip_ref.extractall() extracts all.
        # Let's extract only the 100d file to be efficient.
        zip_ref.extract('glove.6B.100d.txt', path=data_dir)

    print("Cleaning up zip file...")
    os.remove(zip_path)
    
    print("Download and extraction complete!")

if __name__ == '__main__':
    main()
