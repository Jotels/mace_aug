rsync -avz --progress \
  --exclude '.venv' \
  --exclude '__pycache__' --exclude '*.pyc' \
  --exclude '.git' \
  --exclude 'data/' \
  ./ nifl:~/mace_aug/
