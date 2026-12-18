import io
import os
import urllib.request
import zipfile

URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
DOSSIER = os.path.join(os.path.dirname(__file__), "data")

os.makedirs(DOSSIER, exist_ok=True)
contenu = urllib.request.urlopen(URL).read()
zipfile.ZipFile(io.BytesIO(contenu)).extractall(DOSSIER)
print("Données téléchargées dans", DOSSIER)
