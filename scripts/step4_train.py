# =============================================================================
# STEP 4 - Train the LSTM and GRU models (4 folds x 2 architectures x 3 seeds = 24 runs)
# =============================================================================
# "Training" = showing the model a training example (4 days of history), letting it forecast the next
# day, measuring the error against the real answer, and nudging its internal weights to reduce that error.
# One pass over all training examples is an EPOCH. We repeat for many epochs and stop early once the
# error on the VALIDATION period (data it never learns from) stops improving - otherwise the model
# starts memorising the training days (overfitting).
#
# Needs  : `data`, `FOLDS`, `to_kw`, `N_IN`, `N_OUT` from step 2b.
# Output : `model_preds[(fold, arch, seed)]` = test forecasts in kW, shape (14 days, 96, 3);
#          `histories` = the loss curves. Every run is also saved to RUN_DIR on Google Drive, and a run
#          that is already saved is loaded instead of retrained (so a Colab disconnect costs nothing).
#
# Settings can be overridden by defining them in a cell BEFORE this one, e.g.
#     RUN_DIR = '/content/drive/MyDrive/dr_forecasting/runs_e100'; EPOCHS = 100
#     FOLD_LIST = ['winter']; SEEDS = [0]      # a quick trial on one fold
# Use a GPU runtime (Runtime > Change runtime type > T4 GPU): about 5-10x faster than CPU.
# =============================================================================
import os, time, json
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

# Needs from step 2b: data, FOLDS, to_kw, N_IN, N_OUT

# ---- 1. Settings -----------------------------------------------------------------------------
# globals().get('NAME', default) means: use NAME if a cell above defined it, else use the default.
RUN_DIR   = globals().get('RUN_DIR', '/content/drive/MyDrive/dr_forecasting/runs')   # saved on Drive, survives a disconnect
ARCHS     = globals().get('ARCHS', ['lstm', 'gru'])
SEEDS     = globals().get('SEEDS', [0, 1, 2])       # repeat each run with different random starts
UNITS     = globals().get('UNITS', 64)              # size of the recurrent layer
EPOCHS    = globals().get('EPOCHS', 40)             # upper limit; early stopping usually ends sooner
BATCH     = globals().get('BATCH', 64)              # examples per weight update
FOLD_LIST = globals().get('FOLD_LIST', list(FOLDS))
os.makedirs(RUN_DIR, exist_ok=True)
print("GPU:", tf.config.list_physical_devices('GPU') or "none (CPU only, will be slow)")

# ---- 2. The model -------------------------------------------------------------------------------
def build_model(arch):
    # LSTM and GRU are both "recurrent" layers: they read the 384 steps one after another and keep a
    # running summary. GRU is a slightly simpler design with fewer internal gates.
    Layer = {'lstm': keras.layers.LSTM, 'gru': keras.layers.GRU}[arch]
    return keras.Sequential([
        keras.layers.Input(shape=(N_IN, 6)),                  # (timesteps, features)
        Layer(UNITS),                                         # reads the 384 steps, keeps a summary of them
        keras.layers.Dense(N_OUT * 3),                        # summary -> 96 x 3 numbers
        keras.layers.Reshape((N_OUT, 3)),                     # (96 bins, 3 loads), scaled 0..1
    ])

# ---- 3. Train every fold x architecture x seed -----------------------------------------------------
model_preds, histories = {}, {}                               # test forecasts in kW, and the loss curves
log = []
for fold in FOLD_LIST:
    d = data[fold]
    for arch in ARCHS:
        for seed in SEEDS:
            tag = f'{fold}_{arch}_s{seed}'
            f_pred, f_hist = f'{RUN_DIR}/{tag}_pred.npy', f'{RUN_DIR}/{tag}_hist.json'
            # Resume support: if this run was finished before a disconnect, just load its results.
            if os.path.exists(f_pred) and os.path.exists(f_hist):          # already done before a disconnect
                model_preds[(fold, arch, seed)] = np.load(f_pred)
                histories[(fold, arch, seed)] = json.load(open(f_hist))
                print(f"{tag}: loaded from Drive")
                continue
            keras.utils.set_random_seed(seed)                 # fixes the random starting weights, so a run is repeatable
            m = build_model(arch)
            # Adam = the optimiser that does the weight nudges; MSE = mean squared error on the 0..1 loads.
            m.compile(optimizer=keras.optimizers.Adam(1e-3), loss='mse')
            t0 = time.time()
            h = m.fit(d['X_train'], d['y_train'], validation_data=(d['X_val'], d['y_val']),
                      epochs=EPOCHS, batch_size=BATCH, verbose=0,
                      callbacks=[
                          # Stop when validation loss has not improved for 6 epochs; keep the best weights.
                          keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True),
                          # Halve the learning rate (step size) when validation stalls for 3 epochs.
                          keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-5)])
            # Forecast the TEST days (never seen in training), convert 0..1 back to kW, and floor at 0
            # because a load cannot be negative.
            pred_kw = np.clip(to_kw(m.predict(d['X_test'], verbose=0), fold), 0, None)   # back to kW, never below 0
            hist = {k: [float(x) for x in v] for k, v in h.history.items()}
            np.save(f_pred, pred_kw); json.dump(hist, open(f_hist, 'w'))     # save to Drive
            model_preds[(fold, arch, seed)], histories[(fold, arch, seed)] = pred_kw, hist
            # Which epoch had the lowest validation loss (the weights we kept)?
            best = int(np.argmin(hist['val_loss']))
            log.append(dict(run=tag, epochs=len(hist['loss']), best_epoch=best + 1,
                            train_loss=hist['loss'][best], val_loss=hist['val_loss'][best], secs=round(time.time() - t0)))
            print(f"{tag}: {log[-1]['epochs']} epochs, best {best + 1}, val_loss {log[-1]['val_loss']:.4f}, {log[-1]['secs']}s")

# Summary table. How to read it: best_epoch well below the limit = it converged; val_loss much higher
# than train_loss = overfitting. Test days are NOT touched here; they are scored in step 5.
if log:
    print("\n", pd.DataFrame(log).round(4).to_string(index=False))
