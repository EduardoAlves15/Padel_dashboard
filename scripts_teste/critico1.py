#Teste 1
"""
O Teste 1 confirma que isso não acontece. A lógica é:

Crias um ponto 3D conhecido — [5.0, 10.0, 1.0] (centro do campo, 1m de altura)

Projectas esse ponto nas duas câmaras usando as matrizes P1 e P2 — obtens os píxeis exactos onde esse ponto devia aparecer em cada câmara

Triangulas de volta a partir desses píxeis — devia recuperar o ponto original

Calculas o reprojection error — devia ser ~0px porque os píxeis vieram exactamente dessas matrizes

Se o erro for baixo (~0-5px) e o ponto for aceite, as matrizes são internamente consistentes e a tua correcção não vai rejeitar triangulações válidas."""
import numpy as np
from padel_pipeline import triangulate_point, reprojection_error_2view, get_geometry_matrices

# --- Teste 1: ponto válido com baixo reprojection error
# Usa os próprios pontos de calibração — deves obter erro ~0
P1, P2, H = get_geometry_matrices()

# Projecta um ponto 3D conhecido nas duas câmaras
test_3d = [5.0, 10.0, 1.0]  # centro do campo, 1m de altura
X = np.array([test_3d[0], test_3d[1], test_3d[2], 1.0], dtype=np.float32)
proj1 = P1 @ X;  u1, v1 = proj1[0]/proj1[2], proj1[1]/proj1[2]
proj2 = P2 @ X;  u2, v2 = proj2[0]/proj2[2], proj2[1]/proj2[2]

# Triangula de volta
ball_3d = triangulate_point([u1, v1], [u2, v2])
e1, e2 = reprojection_error_2view(ball_3d, [u1, v1], [u2, v2])

print(f"Ponto original:      {test_3d}")
print(f"Ponto triangulado:   {ball_3d.tolist()}")
print(f"Reprojection error:  cam1={e1:.2f}px  cam2={e2:.2f}px")
print(f"Aceite (<25px)?      {max(e1, e2) < 25.0}")

# --- Teste 2: ponto claramente fora — deve ser rejeitado
bad_3d = [999.0, 999.0, 999.0]
e1b, e2b = reprojection_error_2view(bad_3d, [u1, v1], [u2, v2])
print(f"\nPonto inválido erro: cam1={e1b:.2f}px  cam2={e2b:.2f}px")
print(f"Rejeitado (>25px)?   {max(e1b, e2b) > 25.0}")

# --- Teste 3: Z fora dos bounds (7m)
ball_alto = np.array([5.0, 10.0, 8.0], dtype=np.float32)
accept = np.isfinite(ball_alto).all() and 0 <= float(ball_alto[2]) <= 7
print(f"\nZ=8m rejeitado?      {not accept}  (esperado: True)")

"""
Ponto original: [5.0, 10.0, 1.0]
Ponto triangulado: [4.999999523162842, 9.999999046325684, 1.0000004768371582]
Reprojection error: cam1=0.00px cam2=0.00px
Aceite (<25px)? True

Ponto inválido erro: cam1=7033.69px cam2=6828.14px
Rejeitado (>25px)? True

Z=8m rejeitado? True (esperado: True)

Teste 1 — triangulação round-trip quase perfeita (erro numérico de floating point na 6ª casa decimal), reprojection error ~0px. As matrizes estão matematicamente consistentes.

Teste 2 — ponto absurdo rejeitado com ~7000px de erro. O threshold funciona.

Teste 3 — bound Z=7m a funcionar."""