"""Usage: python predict.py "taxi to the mall" """
import sys
import joblib

model = joblib.load("model.joblib")
text = " ".join(sys.argv[1:])
if not text:
    sys.exit('Give a description, e.g. python predict.py "bus ticket"')
print(model.predict([text])[0])
