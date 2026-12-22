## Bonus features
Needs the saved `*_ft.keras` / `*_ft.weights.h5` files in `models/` and `data/class_names.json`.

```
pip install -r api/requirements-bonus.txt     # in the same environment as TensorFlow 2.10
uvicorn app:app --app-dir api                 # API, docs at http://127.0.0.1:8000/docs
streamlit run api/frontend.py                 # front end (second terminal)
python api/realtime.py                        # webcam
```
Quantization: run `notebooks/quantization.ipynb` cell by cell.
