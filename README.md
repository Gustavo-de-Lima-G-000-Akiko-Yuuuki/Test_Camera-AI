# Quadro Branco com IA

![](images/ai_whiteboard.gif)

## Ideia

A ideia deste projeto é transformar qualquer parede ou superfície em um quadro branco interativo utilizando apenas uma câmera RGB comum e sua mão.
Espero que você ache interessante!

## Hardware

- Jetson Xavier NX **JetPack 4.4**
- Câmera Raspberry Pi + ArduCam (Módulo de Sensor 8MP IMX219)

**Observação:** O sistema também funciona no Jetson Nano e TX2.

## Detalhes

Para usar o quadro branco com IA corretamente, é necessário encontrar uma parede ou superfície plana e posicionar a câmera a cerca de 1 metro de distância. Pode ser qualquer parede/superfície, mas o sistema funciona com mais precisão em paredes/superfícies escuras ou claras e uniformes.
Capturamos uma imagem da câmera e a recortamos em formato quadrado. Em seguida, utilizamos **um detector de mão [1] (YOLO[3] - rede neural profunda)** para localizar a mão na imagem. Se houver uma mão, recortamos essa região e a enviamos para **um detector de ponta dos dedos [1] (VGG16 modificada - rede neural profunda)**. Se as pontas dos dedos forem detectadas, utilizamos suas coordenadas para controlar o quadro branco (veja a seção de controle abaixo).

## Executando o Quadro Branco com IA

##### 1. Configure seu dispositivo NVIDIA Jetson ou use seu PC.
- [Jetson Xavier NX](https://developer.nvidia.com/embedded/learn/get-started-jetson-xavier-nx-devkit) com [JetPack 4.4](https://developer.nvidia.com/jetpack-sdk-44-archive) (CUDA 10.2, TensorRT 7.1.3, cuDNN 8.0)
- [Instale o Tensorflow 1.15.3](https://docs.nvidia.com/deeplearning/frameworks/install-tf-jetson-platform/index.html)

##### 2. Baixe o projeto AI Whiteboard: `$ git clone https://github.com/preste-ai/camera_ai_whiteboard.git`

##### 3. Instale os pacotes

Você pode instalar os pacotes necessários via pip usando o arquivo `requirements.txt`:

```python
  pip3 install -r requirements.txt
```

##### 4. Baixe os [pesos ou engines TensorRT](https://drive.google.com/drive/folders/1eDBqbZfoY7XJ3fYv8FEMJ5AZe_3n0sjU?usp=sharing) e coloque-os em `weights` ou `weights/engines`.

**Observação:** Os engines TensorRT atuais funcionam corretamente **somente** em dispositivos Jetson Xavier NX, pois o TensorRT executa perfis específicos do dispositivo durante a fase de otimização. Se quiser usar esses modelos (engines) em outros dispositivos Jetson, converta o modelo `.h5` com o script `h5_to_trt.py` na sua própria plataforma.

##### 5. Configure o modo de energia (ID=2, 15W 6 núcleos): `$ sudo /usr/sbin/nvpmodel -m 2`

##### 6. Inicie o ventilador do dispositivo: `sudo jetson_clocks --fan`

##### 7. Execute o script do quadro branco com IA.

Verifique o arquivo `config.py` e ajuste os parâmetros conforme necessário:
- whiteboard_w : 200 - largura do quadro branco (px)
- whiteboard_h : 200 - altura do quadro branco (px)
- cam_w       : 320 - largura (px) da imagem capturada
- cam_h       : 240 - altura (px) da imagem capturada
- framerate   : 60 - taxa de quadros da câmera (para Raspberry Pi Camera)
- zoom_koef   : 2 - coeficiente de zoom
- confidence_ft_threshold : 0.5 - limiar de confiança do detector de pontas dos dedos
- confidence_hd_threshold : 0.8 - limiar de confiança do detector de mãos

---
Execute a partir do diretório raiz do projeto:

**Dispositivos Jetson**
```python 
  python3 ai_whiteboard.py --rpc --trt 
```
- rpc : usa a câmera Raspberry Pi. Padrão: False
- trt : usa os engines TensorRT. Padrão: False

**Laptop**
```python
  python3 ai_whiteboard.py 
```

###### Gestos de controle
| Desenhar | Mover | Apagar | Limpar | Salvar | 
|:---------------:|:---------------:|:---------------:|:---------------:|:---------------:|
|![](images/to_paint.jpg)|![](images/to_move.jpg)|![](images/to_erase.jpg)|![](images/to_clean.jpg)|![](images/to_save.jpg)|

## Treinamento do Detector de Mãos

#### Conjunto de Dados Personalizado

Um [conjunto de dados personalizado](https://drive.google.com/drive/folders/1rFHtl6A4EKokuOQk-9vqvWV0WiKyRfco?usp=sharing) foi coletado e rotulado (12.000 imagens) para o treinamento. A rotulagem foi feita com [CVAT](https://github.com/openvinotoolkit/cvat).

- Treino: 9.500 imagens
- Validação: 1.000 imagens
- Teste: 1.500 imagens

|  |  |  |  |  | 
|:---------------:|:---------------:|:---------------:|:---------------:|:---------------:|
|![](images/1.jpg)|![](images/2.jpg)|![](images/3.jpg)|![](images/4.jpg)|![](images/5.jpg)|
|![](images/6.jpg)|![](images/7.jpg)|![](images/8.jpg)|![](images/9.jpg)|![](images/10.jpg)|

Execute a partir do diretório raiz do projeto:

```python
 python3 yolo_train.py
```

## Teste do Detector de Mãos

Execute a partir do diretório raiz do projeto:

```python
 python3 yolo_test.py
```

## Converter modelo .h5 para engine TensorRT [2]

A conversão ocorre em 3 etapas:
1. Congelar o grafo e remover nós de treinamento (.h5 -> .pb)
2. Converter o grafo congelado para onnx (.pb -> .onnx)
3. Converter o modelo onnx para engine TensorRT (.onnx -> .engine)

Execute a partir do diretório raiz do projeto:

```python
  python3 h5_to_trt.py --folder weights --weights_file yolo --fp 16
```

- folder weights : caminho da pasta do modelo
- weights_file : nome do arquivo de pesos (**sem .h5**)
- fp : precisão do engine TensorRT (16 ou 32)

### Métricas de detecção de mãos

Para avaliar a precisão da detecção, utilizamos o valor de [IOU](https://medium.com/towards-artificial-intelligence/understanding-iou-metric-in-object-detection-1e5532f06a76). Se o valor de IOU for maior que 0.5, a detecção é considerada correta. Os resultados estão abaixo:


|  | modelo keras antes do treino | modelo keras após o treino | engine TensorRT (fp32) | engine TensorRT (fp16) | 
|:---------------:|:---------------:|:---------------:|:---------------:|:---------------:|
| Acurácia    | 72.68 % | 89.14 % | 89.14 % | 89.07 % |
| Precisão   | 84.80 % | 99.45 % | 99.45 % | 99.45 % |
| Recall      | 50.78 % | 77.24 % | 77.24 % | 77.10 % |

## Desempenho da Solução (Detector de Mãos + Pontas dos Dedos)

Imagem capturada: 320x240  
Jetson Xavier NX: modo de energia ID 2: 15W 6 núcleos

|  | modelo keras | engine TensorRT (fp32) | engine TensorRT (fp16) | 
|:---------------:|:---------------:|:---------------:|:---------------:|
| FPS médio | 12 | 33 | 60 |

## Referências
1. Unified Gesture and Fingertip Detection: https://github.com/MahmudulAlam/Unified-Gesture-and-Fingertip-Detection
2. Guia TensorRT: https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#python_topics
3. YOLO9000: Better, Faster, Stronger: https://arxiv.org/abs/1612.08242
