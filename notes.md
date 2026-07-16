rsync -avz --progress \
  --exclude '.venv' \
  --exclude '__pycache__' --exclude '*.pyc' \
  --exclude '.git' \
  --exclude 'data/' \
  --exclude 'stats/' \
  ./ nifl:~/mace_aug/
