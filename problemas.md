Aqui está a lista completa consolidada de tudo o que identificámos, organizada por prioridade e por ficheiro.

***

## Lista completa de problemas identificados

***

### 🔴 CRÍTICO — afecta directamente a qualidade dos resultados

**1. Reprojection error calculado mas nunca usado para filtrar** [`padel_pipeline.py` · `run_detection_stage`]
O erro é calculado e guardado para debug, mas nunca entra no critério de aceitação da triangulação. Triangulações com centenas de píxeis de erro passam como válidas.

**2. Sem desambiguação quando YOLO detecta múltiplas bolas** [`padel_pipeline.py` · `run_detection_stage`]
Pegas sempre em `boxes[0]` — a detecção mais confiante. Se houver dois falsos positivos acima do threshold, não há nenhuma lógica de desambiguação por posição prevista.

**3. Normalização de pose usa keypoint 0 (nariz) sem escala** [`padel_pipeline.py` · `normalize_pose_for_action`]
Só subtrais a posição do nariz. Sem normalização de escala nem de rotação. Jogadores a distâncias diferentes da câmara têm skeletons de tamanhos completamente diferentes — o modelo Keras recebe inputs inconsistentes com o que foi treinado.

**4. Buffer de acções não tem supressão de repetidos** [`padel_pipeline.py` · `analyze_stage`]
O modelo classifica a cada frame com a janela dos 30 frames mais recentes. Um Forehand no frame 50 vai aparecer como Forehand nos frames 50 a 79 sem interrupção. Não há detecção de "novo gesto".

**5. `GEOMETRY_ISSUES` global não é limpa entre runs** [`padel_pipeline.py` · global]
Correr a análise duas vezes na mesma sessão Streamlit acumula issues de runs anteriores. O `issue_lookup` no `refine_ball_stage` vai usar dados de uma run passada.

***

### 🟠 IMPORTANTE — afecta fiabilidade dos dados

**6. Y da bola clipado em vez de NaN** [`padel_pipeline.py` · `refine_ball_stage`]
`df_ball["y"].clip(0, 20)` introduz pontos fictícios nas extremidades do campo. Como consequência, `is_out` para Y nunca dispara no `analyze_stage` porque os valores foram forçados para dentro dos limites.

**7. Filtro de velocidade usa frame anterior directo, não último válido** [`padel_pipeline.py` · `refine_ball_stage`]
Se `prev` é NaN (frame removido), o filtro não actua. Um burst de detecções erradas após oclusão passa sempre pelo filtro de velocidade.

**8. `fps=50` hardcoded em 3 sítios diferentes** [`padel_pipeline.py` · `refine_ball_stage`, `analyze_stage`, `ball_metrics_from_any_schema`]
Nenhum dos três usa o `fps` passado como parâmetro ao `analyze_stage`. Se o vídeo for a 25fps ou 60fps, todos os cálculos de velocidade estão errados.

**9. Keypoints de pose sem filtro de confiança por articulação** [`padel_pipeline.py` · `run_detection_stage`]
O YOLO Pose devolve scores de visibilidade por keypoint mas não os guardas. Articulações invisíveis retornam `(0, 0)` e entram no buffer de acções como dados válidos.

**10. Vídeos não têm sincronização activa** [`padel_pipeline.py` · `run_detection_stage`]
Assumes que os dois vídeos estão perfeitamente em sync. FPS ligeiramente diferentes (49.97 vs 50.0) introduzem desfasamento crescente — no frame 100 já podes ter 2+ frames de diferença entre câmaras, corrompendo a triangulação.

**11. `solvePnP` com 4 pontos coplanares é geometricamente instável** [`padel_pipeline.py` · `projection_matrix`]
Todos os pontos do campo têm Z=0 (chão), criando ambiguidade de pose no `solvePnP`. Para pontos coplanares o correcto seria usar `SOLVEPNP_IPPE` ou derivar P directamente da homografia.

**12. Y-shift global mascara calibração errada** [`padel_pipeline.py` · `refine_ball_stage`]
Se o Y mediano for negativo, aplicas um shift a toda a trajectória em vez de corrigir a calibração. Os erros relativos entre pontos continuam iguais.

**13. Posições dos jogadores não são suavizadas** [`padel_pipeline.py` · `refine_ball_stage`]
A bola tem interpolação + rolling mean. Os jogadores não têm nenhum suavizamento — jitter frame a frame visível nos gráficos de posição.

**14. `NaN` escrito directamente no JSON** [`padel_pipeline.py` · `refine_ball_stage`]
`json.dump` em Python converte `float('nan')` para `NaN` sem aspas, que não é JSON válido. JavaScript, APIs e a maioria dos parsers não reconhecem. Devia ser `null`.

***

### 🟡 RELEVANTE — afecta robustez e manutenibilidade

**15. Modelos recarregados do disco a cada run** [`padel_pipeline.py` / `dashboard_app.py`]
`load_ball_model`, `load_pose_model` e `load_action_model` são chamados em cada análise. Devia usar `st.session_state` para cachear os modelos após o primeiro load.

**16. `st.session_state` sem inicialização** [`dashboard_app.py` · `main`]
`st.session_state.ball_model_path` (e pose/action) são acedidos sem serem inicializados primeiro. Crasha com `KeyError` se o utilizador clicar "Executar" sem ter feito upload nessa sessão.

**17. `top_ids` calculado duas vezes independentemente** [`padel_pipeline.py` · `refine_ball_stage` e `analyze_stage`]
A mesma lógica de selecção dos top-4 jogadores está duplicada. Se os dados mudarem entre stages, os IDs podem ser inconsistentes.

**18. `action_model.predict()` chamado frame a frame com batch size 1** [`padel_pipeline.py` · `analyze_stage`]
~480 chamadas individuais ao modelo Keras para 4 jogadores × 150 frames. Muito ineficiente — o overhead de setup de tensor é maior que a inferência. Devia ser batch ou de N em N frames.

**19. Velocidade frame 0 é sempre 0 km/h** [`padel_pipeline.py` · `analyze_stage`]
`max(idx-1, 0)` no frame 0 compara a bola consigo mesma. Resulta em speed=0 sempre no primeiro frame — distorce o início do gráfico de velocidade.

**20. Cap de 160 km/h substitui por valor concreto em vez de NaN** [`padel_pipeline.py` · `analyze_stage`]
Speeds > 160 são escritos como `160.0` no relatório. Nos gráficos aparecem como plateaus artificiais a 160 km/h em vez de serem excluídos da análise.

**21. Tracking de jogadores só na câmara principal** [`padel_pipeline.py` · `run_detection_stage`]
A câmara secundária só é usada para triangulação da bola. Jogadores ocluídos na câmara principal são perdidos mesmo que visíveis na secundária.

**22. Ficheiros temporários nunca são limpos** [`dashboard_app.py`]
Cada run cria uma nova pasta `tempdir` com os vídeos carregados. Acumula em disco indefinidamente.

**23. Limite Z de 15m na detecção, 7m no refinamento** [`padel_pipeline.py` · `run_detection_stage` e `refine_ball_stage`]
O threshold de 15m no stage 1 é demasiado permissivo para padel (máximo real ~7m). Devia ser consistente: 7m em ambos os stages.

**24. `preview_image()` tenta abrir vídeo com Pillow** [`padel_pipeline.py` · `preview_image`]
`Image.open()` não suporta ficheiros de vídeo. Sempre retorna `None` silenciosamente. Para thumbnail real precisas de `cv2.VideoCapture` para extrair o primeiro frame.

***

### 🔵 BOM-TER — qualidade e dissertação

**25. Caminhos hardcoded para os modelos** [`padel_pipeline.py` · constantes]
`DEFAULT_BALL_MODEL`, `DEFAULT_POSE_MODEL` e `DEFAULT_ACTION_MODEL` apontam para `C:\Users\edual\Desktop\...`. Não funciona em nenhum outro PC.

**26. Sem README** [repositório]
Nenhum utilizador externo consegue reproduzir o projeto.

**27. Sem logging estruturado** [`padel_pipeline.py`]
Tudo são `print()` ou silêncio. Dificulta debug em produção.

**28. Sem testes unitários** [repositório]
As funções de geometria (`triangulate_point`, `reprojection_error_2view`, `to_meters_from_homography`) são matematicamente críticas e não têm nenhum teste.

**29. Sem docstrings nos cálculos matemáticos** [`padel_pipeline.py`]
Para a dissertação, as fórmulas de homografia, triangulação e reprojection error deviam ter referências bibliográficas no código.

**30. Progresso real dentro do `run_detection_stage`** [`dashboard_app.py`]
A barra de progresso salta de 0% para 30% de uma vez no final do stage. Devia actualizar a cada N frames para o utilizador ver progresso real.

