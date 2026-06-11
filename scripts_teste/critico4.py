import numpy as np

ACTION_CLASSES = ["Backhand", "Dropshot", "Forehand", "Other", "Serve", "Smash"]
threshold = 0.70

last_action = {"action": "Neutro", "frame": -30, "peak_conf": 0.0}
actions_output = []

# Simula: Forehand com confiança a subir (frames 0-7) e a descer (frames 8-14),
# depois Smash novo no frame 40
confidences = [0.71, 0.75, 0.80, 0.85, 0.90, 0.88, 0.82, 0.76, 0.72,  # Forehand
               0.68, 0.60, 0.55, 0.50, 0.48, 0.45,                       # abaixo threshold
               *[0.45]*25,                                                  # neutro
               0.85, 0.88, 0.91, 0.89, 0.86]                              # Smash

gesture =     ['Forehand']*15 + ['Other']*25 + ['Smash']*5

for idx, (conf, gest) in enumerate(zip(confidences, gesture)):
    prediction = np.zeros(6)
    prediction[ACTION_CLASSES.index(gest)] = conf
    best_conf = float(np.max(prediction))
    best_action = ACTION_CLASSES[int(np.argmax(prediction))]

    if best_conf >= threshold:
        prev = last_action
        frames_since_last = idx - prev["frame"]
        same_action = best_action == prev["action"]

        if same_action and frames_since_last < 30:
            if best_conf > prev["peak_conf"]:
                action = best_action
                last_action = {"action": best_action, "frame": idx, "peak_conf": best_conf}
            else:
                action = "Neutro"
        else:
            action = best_action
            last_action = {"action": best_action, "frame": idx, "peak_conf": best_conf}
    else:
        action = "Neutro"

    actions_output.append((idx, action, round(conf, 2)))

eventos = [(i, a, c) for i, a, c in actions_output if a not in ("Neutro", "A aguardar...")]
print("Eventos detectados:")
for i, a, c in eventos:
    print(f"  Frame {i:3d}: {a} ({c:.0%})")

"""Frames 0-4:  confiança a subir  (71% → 90%)   — deve registar
Frames 5-8:  confiança a descer (88% → 72%)   — deve parar
Frames 9-39: abaixo do threshold              — Neutro
Frames 40-42: Smash a subir    (85% → 91%)   — deve registar
Eventos detectados:
  Frame   0: Forehand (71%)
  Frame   1: Forehand (75%)
  Frame   2: Forehand (80%)
  Frame   3: Forehand (85%)
  Frame   4: Forehand (90%)
  Frame  40: Smash (85%)
  Frame  41: Smash (88%)
  Frame  42: Smash (91%)
"""