# Imagem para 3D local

Interface local para os modelos [Hunyuan3D-2.1 e Hunyuan3D-2mv](https://github.com/Tencent-Hunyuan/Hunyuan3D-2), da Tencent. Gera um GLB com malha e textura UV a partir de uma imagem ou de vistas de um turnaround.

## Iniciar neste computador

Execute `iniciar.ps1` no PowerShell, ou rode:

```powershell
powershell -ExecutionPolicy Bypass -File .\iniciar.ps1
```

A interface abre em `http://127.0.0.1:7861`. Para uma imagem, use **Gerar modelo**. Para um turnaround, você pode enviar as vistas separadas no painel **Turnaround: várias vistas**, ou enviar a folha **Completo** no painel **Turnaround em uma imagem**. No segundo caso, escolha a disposição dos quadros, confira os recortes e identifique frente, costas e lados antes de gerar. O resultado pode ser girado na página e baixado em GLB.

## Instalar em outro computador

Copie a pasta do aplicativo (sem `.venv*`, `models/` e `jobs/`) ou clone o repositório. O computador precisa de GPU NVIDIA, [Git](https://git-scm.com/download/win) e [uv](https://docs.astral.sh/uv/). Depois rode:

```powershell
powershell -ExecutionPolicy Bypass -File .\instalar.ps1
```

O script baixa os motores, cria o ambiente Python `.venv-mv` com as versões listadas em `requirements-mv.txt` e baixa vários GB. O `ImagemTo3D.exe` roda o servidor com o `.venv-mv` e oferece rodar esse instalador quando o ambiente não existe. Se o app já estiver aberto com arquivos antigos, o `.exe` o reinicia; durante uma geração ele espera e avisa. Os ambientes Python não podem ser copiados de um computador para outro.

O TripoSR e o TRELLIS.2 foram removidos para liberar cerca de 29 GB. Os pesos multivista (~5 GB) são baixados na primeira geração e guardados em `models/`. O aplicativo não envia suas imagens para o Tripo Studio. Imagens e modelos gerados ficam em `jobs/`.

**Stable Fast 3D** (opcional, fora do caminho principal da página) fica num ambiente próprio, `.venv-sf3d`. Rode `powershell -ExecutionPolicy Bypass -File .\instalar-sf3d.ps1`: ele exige o Visual Studio 2022 Build Tools com C++ (`winget install --id Microsoft.VisualStudio.2022.BuildTools -e --override "--add Microsoft.VisualStudio.Workload.VCTools --includeRecommended --passive"`) e compila os módulos de UV e textura; sem o CUDA Toolkit, o baker usa o processador. O modelo [stabilityai/stable-fast-3d](https://huggingface.co/stabilityai/stable-fast-3d) é protegido: peça acesso e faça login no Hugging Face antes de usar.

O modo multivista usa o modelo oficial Hunyuan3D-2mv para gerar a forma. O aplicativo projeta as cores das vistas sobre uma textura UV dentro do GLB. Frente, costas e os dois lados determinam a forma; topo, baixo e ângulos 3/4 também contribuem para a textura. Fotos de cabeça, braço, perna, torso, mãos e pés ficam salvas como referências, sem uso na superfície. Na folha, o cartão "+" depois do último recorte adiciona outro ponto de vista, escolhido na folha inteira. A opção "Outra (escrever)" aceita qualquer nome de parte; a imagem é salva como `parte-NN.png`, com o nome em `partes.json`. "Lado esquerdo" é o lado esquerdo do personagem: na imagem, o rosto aponta para a esquerda.

### Hunyuan 2.1 (uma imagem, só a forma)

Testado numa RTX 3060 Ti de 8 GB com os pesos de 7,4 GB em `models/hunyuan21-int8`: cerca de 2 min e meio por modelo, com pico de 1 GB alocado pelo PyTorch. Sai sem textura. Na única imagem testada a forma ficou próxima da do modelo de várias vistas, com mais detalhe no rosto e no peito, mas com alguns fragmentos soltos.

A página tem um só caminho: envie a frente (e outras vistas, se tiver) ou uma folha, e o app escolhe os motores. A forma vem do Hunyuan 2.1 quando os pesos estão instalados, com o Hunyuan 2mv como reserva; a cor vem de todas as vistas. A posição de cada câmera, incluindo giro e inclinação, é estimada pela silhueta.

Medido numa RTX 3060 Ti de 8 GB: a forma pelo Hunyuan 2.1 usa cerca de 1,5 GB de memória de vídeo; o 2mv de reserva, carregado uma parte de cada vez, cerca de 3,4 GB. A remoção de fundo e a textura rodam no processador (cerca de 1 minuto para um modelo de 190 mil triângulos). O servidor só atende a própria página, em 127.0.0.1 ou localhost.

Na página, "Simetria" copia o lado esquerdo ou direito do personagem para o outro depois de gerar a forma, num plano procurado pela própria malha. O que existir só no lado descartado some.

É possível escolher até 6 folhas de uma vez; se a mesma vista aparecer em mais de uma, fica a nomeada pelo rótulo ou a maior, e as outras entram como "Ignorar". Na folha com várias vistas, a distribuição "Automática" encontra cada pose sozinha, ignora títulos, linhas de referência, silhuetas de escala e painéis de detalhe, e dá nome a cada pose pelo rótulo escrito ao lado (lido com o OCR do próprio Windows, `ocr_windows.ps1`). Sem rótulo, o nome vem da forma: contorno simétrico é frente ou costas, assimétrico é lado; a primeira pose simétrica é tratada como frente. Lados e vistas 3/4 trocados são corrigidos na textura pelo encaixe da silhueta. As outras distribuições fixas continuam disponíveis.

### Textura, materiais e esqueleto

- **Alinhamento:** cada vista é encaixada na silhueta da malha, com correção de giro e de lado trocado. A página mostra a porcentagem de encaixe.
- **Emendas:** partes escondidas não recebem cor de vistas que não as enxergam; elas copiam a cor da superfície vista mais próxima.
- **Materiais por região:** escolha metal, tecido, cabelo etc. para cada cor principal do modelo. A separação é por cor, então peças de mesma cor recebem o mesmo material.
- **Mapa normal:** opcional e desligado por padrão. É só sombreamento.
- **Tamanho da malha:** em "Atualizar cor e textura", escolha Máximo (malha original), Web (30 mil triângulos) ou Jogo (10 mil). Nas versões menores a cor e o mapa normal são lidos da malha original, que não é alterada. No personagem testado (183 mil triângulos) as três ficaram quase iguais à distância; de perto, a de 10 mil mostra o contorno um pouco facetado no cabelo. Aplicar a textura leva cerca de 2 a 3 minutos. A redução não cria anéis de arestas para animação.
- **Quadriláteros (Instant Meshes):** a opção "Quadriláteros para editar e animar" refaz a malha em cerca de 10 mil quadriláteros regulares com o [Instant Meshes](https://github.com/wjakob/instant-meshes) e grava o detalhe da malha original no mapa normal. O GLB guarda cada quadrilátero como dois triângulos; no Blender, Alt+J junta os pares. As faces seguem a forma, mas não criam os anéis em volta de olhos e boca que uma topologia de rosto feita à mão teria.
- **STL para impressão 3D:** escolha a altura (10 a 1000 mm) e clique em "Baixar STL". Sai só a forma, centralizada, apoiada no plano e com Z para cima. Confira no fatiador a espessura de partes finas.
- **Visualizador:** intensidade e direção da luz, cor do fundo e giro automático. Para mudar o código, edite `viewer-src.js` e recompile: `node_modules\.bin\esbuild viewer-src.js --bundle --minify --format=iife --outfile=viewer.js`.
- **Detalhe da forma:** "Alto" usa octree 320 e volta para 256 se faltar memória de vídeo. Não recupera o que o modelo não consegue inferir.
- **Esqueleto:** o botão usa o Blender instalado (ou `BLENDER_PATH`) para criar ossos e pesos em humanoides em pé. As juntas são estimadas; mãos encostadas no corpo podem deixar pequenas falhas.

- **Textura por IA (experimental):** o botão "Gerar textura por IA" usa o Hunyuan3D-Paint em modelos do turnaround. Testado numa RTX 3060 Ti de 8 GB: cerca de 3 minutos e pico de 4,6 GB, com a malha reduzida para 60 mil faces. Na primeira vez baixa cerca de 9,5 GB para `models/tencent/Hunyuan3D-2`. Sai como um GLB separado; a textura padrão não muda. No personagem testado as emendas ficaram mais limpas, mas a IA perdeu detalhes e trocou o rosto mecânico por um humano. O rasterizador em `paint_compat/` substitui o módulo C++ do motor, então não é preciso compilar nada.

As condições de uso de cada modelo estão em [LICENCAS.md](LICENCAS.md). Testes: `.venv-mv\Scripts\python.exe -m tests.test_texture`, `-m tests.test_app`, `-m tests.test_lod`, `-m tests.test_symmetry`, `-m tests.test_server`, `-m tests.test_cutout`, `-m tests.test_sheet_views`, `-m tests.test_launcher`, `-m tests.test_retexture`, `-m tests.test_paint` e `-m tests.test_rasterizer`.

O envio de uma folha única aceita PNG, JPG ou WebP com até 80 MB e 48 megapixels. A imagem original é preservada como `complete-original.*` e uma prévia menor aparece em **Completo**. O programa divide a folha em quadros iguais: três, quatro, cinco, seis, oito ou dez lado a lado; grades 2×2, 3×2, 4×2 ou 5×2; ou quatro empilhados. Confira as prévias e escolha o nome de cada vista; para quadros de largura ou altura diferente, envie as vistas separadamente. Os campos de partes do corpo também podem acompanhar o envio da folha.

Neste computador, o modo multivista foi testado com frente, esquerda e costas do exemplo oficial, inclusive enviadas como uma única folha. O GLB abriu em pé no Blender 5.3 e no visualizador da página. A exportação remove fragmentos isolados muito pequenos da malha; isso não garante que todo resultado seja fechado ou que detalhes finos sejam reconstruídos corretamente.

A texturização foi testada com o exemplo oficial: olhos, cabelo e roupa apareceram coloridos no GLB importado no Blender. A projeção de cor roda na CPU após a geração da forma e não precisa baixar outro modelo de IA. Se essa etapa falhar, a malha sem textura continua disponível e o erro aparece na página. A textura UV padrão tem 2048 × 2048 pixels.

O GLB de download é transformado para ficar em pé. Modelos antigos feitos pelo TripoSR continuam abrindo: o `mesh.glb` original fica em `jobs/<id>/0/` e a versão em pé é `mesh-upright-v2.glb`.

O controle de densidade do modo de uma imagem ajusta a amostragem da superfície, não o conhecimento do modelo. A textura projetada copia cores e detalhes visíveis das imagens; regiões ocultas recebem uma aproximação e podem apresentar emendas. Na seção **Atualizar cor e textura**, você pode enviar vistas novas e refazer a textura sem reconstruir a forma. É possível escolher 1024 ou 2048 pixels, ajustar a aparência metálica e a aspereza do material inteiro e reduzir a iluminação já presente nas fotos. Essa última opção usa uma correção aproximada de luminosidade; pode suavizar gradientes que pertencem à cor original, então compare o resultado. As imagens não enviadas continuam como antes. Uma atualização com erro preserva o último GLB texturizado.

O fluxo de geometria, abertura UV e texturização em separado segue conceitos descritos na [documentação pública de texturização do Meshy](https://docs.meshy.ai/en/webapp/guides/3d-model/ai-texturing) e na [API multivista](https://docs.meshy.ai/en/api/v2/multi-image-to-3d). O Meshy descreve modelos próprios capazes de gerar texturas a partir de imagens ou texto e, opcionalmente, mapas de metal, aspereza e normais. Este aplicativo faz projeção de cor das imagens; os mapas de metal e aspereza vêm das escolhas de material por cor, não de um modelo de IA, e nada do código privado do Meshy é usado. A qualidade não equivale necessariamente à texturização generativa do Meshy ou do Tripo AI.

Os levantamentos adicionais de Neural4D e Hyper3D estão em [NEURAL4D_HYPER3D_RESEARCH.md](NEURAL4D_HYPER3D_RESEARCH.md). As páginas públicas ajudam a identificar controles úteis, mas não revelam os modelos nem o código do servidor.

A comparação dos projetos abertos TRELLIS.2, Hunyuan3D-2.1, Stable Fast 3D e InstantMesh está em [OPEN_MODELS_RESEARCH.md](OPEN_MODELS_RESEARCH.md). O candidato mais adequado para um futuro backend de imagem única é o Stable Fast 3D, enquanto Hunyuan3D-2mv continua sendo o caminho mais apropriado para o turnaround neste computador.
