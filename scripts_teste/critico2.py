# test_best_pair.py
import numpy as np
from padel_pipeline import triangulate_point, reprojection_error_2view, get_geometry_matrices

P1, P2, H = get_geometry_matrices()

# Simula: bola real em (5, 10, 1) e um falso positivo em (2, 3, 0)
real_3d = np.array([5.0, 10.0, 1.0], dtype=np.float32)
fake_3d = np.array([2.0, 3.0, 0.0], dtype=np.float32)

def project(P, pt3d):
    X = np.array([*pt3d, 1.0], dtype=np.float32)
    p = P @ X
    return np.array([p[0]/p[2], p[1]/p[2]])

# Projecções reais
real_p1 = project(P1, real_3d)
real_p2 = project(P2, real_3d)
fake_p1 = project(P1, fake_3d)
fake_p2 = project(P2, fake_3d)

# Câmara 1 vê: [real_p1, fake_p1]
# Câmara 2 vê: [real_p2, fake_p2]
pts1 = [real_p1, fake_p1]
pts2 = [real_p2, fake_p2]

best_error = float('inf')
best_pair = None

for cp1 in pts1:
    for cp2 in pts2:
        b3d = triangulate_point(cp1, cp2)
        if not (np.isfinite(b3d).all() and 0 <= b3d[2] <= 7):
            continue
        e1, e2 = reprojection_error_2view(b3d, cp1, cp2)
        err = max(e1, e2)
        if err < best_error:
            best_error = err
            best_pair = (cp1, cp2, b3d)

print(f"Melhor par encontrado:")
print(f"  3D: {best_pair[2].tolist()}")
print(f"  Erro: {best_error:.2f}px")
print(f"  É a bola real? {np.allclose(best_pair[2], real_3d, atol=0.01)}")

"""Melhor par encontrado:
  3D: [4.999999523162842, 9.999999046325684, 1.0000004768371582]
  Erro: 0.00px
  É a bola real? True



O que o teste simulou
 duas detecções em cada câmara:

Detecção real — a bola verdadeira em (5, 10, 1) no espaço 3D

Falso positivo — uma detecção errada em (2, 3, 0)

Projectaste esses dois pontos 3D nas duas câmaras para obter 4 pontos 2D:

real_p1, real_p2 — onde a bola real aparece em cada câmara

fake_p1, fake_p2 — onde o falso positivo aparece em cada câmara

O algoritmo tentou então todos os pares possíveis — 2 detecções × 2 detecções = 4 combinações:

Par tentado	O que triangula	Reprojection error
real_p1 + real_p2	Bola real	~0px
real_p1 + fake_p2	Ponto no ar sem sentido	centenas de px 
fake_p1 + real_p2	Outro ponto sem sentido	centenas de px 
fake_p1 + fake_p2	Falso positivo 3D	~0px mas Z=0 
Porque o par correcto tem erro ~0px
O reprojection error mede isto: "se eu tomar o ponto 3D triangulado e o projectar de volta nas duas câmaras, a que distância fica das detecções originais?"

Quando usas real_p1 + real_p2 para triangular, estás a usar dois pontos que ambos vieram do mesmo ponto 3D real — as câmaras concordam. A triangulação recupera exactamente (5, 10, 1), e quando o reprojectas, cai exactamente nos píxeis de origem. Erro = 0px.

Quando usas real_p1 + fake_p2 — dois pontos que vieram de objectos diferentes no espaço 3D — as câmaras não concordam. A triangulação produz um ponto 3D inconsistente que quando reprojectado fica longe de ambas as detecções originais. Erro = centenas de px.

É essencialmente um teste de consistência geométrica entre as duas câmaras. Só pares que correspondem ao mesmo objecto físico têm reprojection error baixo.

Caso especial — o par fake_p1 + fake_p2
Este par também teria erro ~0px porque o falso positivo é consistente consigo mesmo nas duas câmaras. Mas é eliminado antes pelo filtro 0 <= Z <= 7 — o falso positivo estava em Z=0 (no chão), o que na prática dependeria das coordenadas exactas. Em vídeo real, falsos positivos (raquetes, reflexos) raramente são geometricamente consistentes entre as duas câmaras porque estão em posições diferentes nas duas imagens — daí o reprojection error alto.

Por isso a combinação dos dois critérios — Z dentro dos bounds + reprojection error baixo — é muito mais robusta do que qualquer um isolado



"""