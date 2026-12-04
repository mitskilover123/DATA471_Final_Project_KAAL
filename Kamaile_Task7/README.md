
test predictions:  python task7_train.py --predict --devx /path/test.X --model /path/final_model.pkl.gz --path task7_predictions.CT

produce model: python task7_train.py --train --trainx /path/train.X --trainy /path/train.CT --devx /path/dev.X --devy /path/dev.CT 