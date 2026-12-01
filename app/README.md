# Real-time Activity Recognition Web App

Recognizes 5 activities (Walking, Jogging, Stairs, Sitting, Standing) from smartphone sensors in the browser.

- Input: phone accelerometer + gyroscope (DeviceMotion API), resampled to 20 Hz, 5-second windows
- Model: Random Forest (40 trees, depth 10), exported to JSON and run in JavaScript (`har.js`)
- Accuracy: 0.908 (subject-wise 10-fold CV on WISDM phone data)
- `index.html`: the built app (model and demo data embedded). Motion sensors require HTTPS, so deploy it, for example with Netlify Drop or GitHub Pages, and open it on a phone.
- Build: `build_dataset.py` → `eval_models.py` → `export_model.py` → `build_app.py`. `parity_test.js` checks that Python and JavaScript give the same output.
