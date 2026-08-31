# Diffusion 기반 이미지 생성 (MNIST)

Mini GPT 프로젝트에서 다룬 자기회귀(autoregressive) 생성("한 번에 하나씩 추가")과 대비되는, "여러 단계에 걸쳐 점진적으로 노이즈를 제거해가는" 생성 방식을 다루는 프로젝트. 데이터셋은 MNIST 손글씨 숫자(가장 단순한 이미지)로 시작해 핵심 메커니즘에 집중한다.

## 1. Forward Process (노이즈 섞기)

이미지 생성은 "정답이 없는 문제"다. 기존에 다룬 분류·회귀·판별 모델과 달리, "이 조건에서 나와야 할 정확한 이미지"라는 게 애초에 존재하지 않는다. Diffusion은 이 문제를 "정답이 있는 프록시 문제"로 바꿔치기해서 푼다: 원본 이미지에 직접 노이즈를 섞고, 모델에게 "섞인 노이즈가 정확히 뭐였는지 맞혀봐"라고 학습시킨다. 노이즈를 넣은 게 나 자신이므로 정답을 이미 알고 있다는 점이 이 프록시 문제를 성립시킨다.

노이즈는 한 번에 섞는 대신 T=1000 스텝에 걸쳐 점진적으로 섞는다. forward 자체는 한 번에 섞든 나눠 섞든 결과(순수 노이즈)가 같지만, 나중에 다룰 reverse process(노이즈 제거)가 "작고 예측 가능한 한 걸음"으로 문제를 쪼갤 수 있도록, forward도 그에 맞춰 여러 단계로 설계한다.

한 스텝의 노이즈 추가는 $x_t = \sqrt{\alpha_t}\,x_{t-1} + \sqrt{\beta_t}\,\epsilon_t$ ($\alpha_t=1-\beta_t$)로 정의하며, 매 스텝 순차 계산 대신 누적곱 $\bar\alpha_t = \alpha_1\alpha_2\cdots\alpha_t$를 이용하면 $x_0$에서 $x_t$로 한 번에 점프하는 식을 유도할 수 있다:

$$x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon$$

이 계수 설계의 핵심 목적은 매 스텝을 거쳐도 $x_t$의 분산이 항상 1로 유지되도록 하는 것이다. $x_0$, $\epsilon$이 각각 분산 1이라 하면 $Var(x_t) = \bar\alpha_t + (1-\bar\alpha_t) = 1$로, $\bar\alpha_t$ 값과 무관하게 분산이 정확히 보존됨을 직접 검산했다. 덕분에 t=1000(순수 노이즈)에서 $x_t$가 정확히 표준정규분포를 따르게 되어, 나중에 생성 시 "표준정규분포에서 랜덤하게 하나 뽑아 시작하면 된다"는 시작점이 보장된다.

β_t는 선형 스케줄로 균등 증가하도록 설계했다(0.0001 → 0.02). 처음에는 "β 자체의 상대적 증가율은 초반이 크니까(0.0001→0.0002는 100% 증가) 이미지도 초반에 더 급격히 변하는 것 아닌가" 의심했지만, 직접 계산해보니 정반대였다: 실제 이미지 변화량을 결정하는 건 β의 증가율이 아니라 그 스텝의 $\sqrt{1-\beta_t}$ 값 자체이며, t=1에서는 이전 이미지의 99.995%가 살아남지만 t=1000에서는 약 98.995%만 살아남아 **오히려 후반 스텝이 한 스텝당 이미지를 훨씬 크게 바꾼다.** 초반엔 이미지 구조가 뚜렷해 작은 노이즈로도 충분히 무너뜨릴 수 있고, 후반엔 이미 노이즈투성이라 크게 흔들어도 손해가 적기 때문이라는 설계 의도로 이해했다. $\alpha_t$가 항상 1 미만이므로 누적곱 $\bar\alpha_t$는 t에 따라 무조건 단조 감소한다.

```python
import torch

T = 1000
beta_start = 0.0001
beta_end = 0.02

betas = torch.linspace(beta_start, beta_end, T)
alphas = 1.0 - betas
alpha_bars = torch.cumprod(alphas, dim=0)

def add_noise(x0, t, alpha_bars):
    alpha_bar_t = alpha_bars[t]
    noise = torch.randn_like(x0)
    xt = torch.sqrt(alpha_bar_t) * x0 + torch.sqrt(1 - alpha_bar_t) * noise
    return xt, noise
```

MNIST 숫자 5 이미지 한 장에 t=100/500/999로 노이즈를 입혀 시각적으로 검증: t=100은 형체가 뚜렷, t=500은 흐릿하게만 남음, t=999는 거의 완전한 노이즈로 이론과 일치했다. `alpha_bars[0]=0.9999`, `alpha_bars[-1]=4.04e-05`로 수치적으로도 확인.

여러 개의 독립 노이즈 항을 하나의 노이즈로 합치는 유도 과정에서, 분산 덧셈 법칙($Var(X+Y)=Var(X)+Var(Y)$, 독립일 때만 성립)을 재사용했다 — mini-gpt의 Self-Attention 스케일링 유도 때와 같은 도구.

## 2. Reverse Process — 무엇을 예측하게 할 것인가

생성 시점에는 forward와 반대 상황이다. 노이즈를 섞을 때는 $x_0$와 $\epsilon$을 둘 다 알고 있었지만, 생성할 때 가진 건 순수 노이즈 $x_T$ 하나뿐이고 $x_0$도 $\epsilon$도 모른다. $x_t = \sqrt{\bar\alpha_t}x_0 + \sqrt{1-\bar\alpha_t}\epsilon$을 대수적으로 거꾸로 풀 수 없는 이유도 여기 있다 — 방정식은 하나($x_t$)인데 미지수는 두 개($x_0$, $\epsilon$)라서, 하나의 $x_t$를 만족하는 $(x_0,\epsilon)$ 조합이 무한히 많다. $x_T$가 애초에 특정 원본에서 나온 게 아니라 순수 랜덤값이라는 사실도 이와 같은 얘기 — 유일한 정답이라는 게 존재하지 않는다.

따라서 신경망이 "이 $x_t$엔 대략 이런 노이즈가 섞여있었을 가능성이 높다"를 데이터로부터 통계적으로 학습해야 한다. 예측 대상을 $x_0$, $x_{t-1}$, $\epsilon$ 중 무엇으로 할지 선택지가 있는데, DDPM 방식을 따라 **노이즈 $\epsilon$을 예측**하도록 설계한다. 신경망이 $\epsilon$을 알려주면 미지수가 하나($x_0$)로 줄어 위 식을 정확히 풀 수 있으므로, "$x_0$를 직접 맞히기"와 "$\epsilon$을 맞히고 역산하기"는 수학적으로 동치다. 다만 표준정규분포라는 고정된 스케일의 목표값을 맞히는 쪽이 학습이 더 안정적이라 $\epsilon$ 예측을 택한다.

### 왜 t 정보를 함께 입력해야 하는가

t=50과 t=900은 노이즈가 섞인 정도가 전혀 다르므로(전자는 원본이 많이 남고, 후자는 거의 다 뒤덮임), 같은 신경망이 이 둘을 다르게 처리하려면 "지금 몇 번째 단계인지"를 알아야 한다. mini-gpt에서 위치 임베딩 없이는 Self-Attention이 토큰 순서를 구별 못 했던 것과 같은 구조의 문제 — time embedding으로 t를 벡터화해 모델에 함께 넣어준다.

단순 정수 룩업 테이블(`nn.Embedding`)도 원리상 작동은 하지만, 실전에서는 학습 때 정확히 등장하지 않은 t(예: 샘플링 스텝을 줄여 20칸씩 건너뛰는 경우)를 다뤄야 할 상황이 생긴다. 룩업 테이블은 각 행이 독립적으로 학습되어 "이웃한 t끼리 벡터가 비슷하다"는 보장이 없는 반면, sin/cos 기반의 **고정된(학습되지 않는) 함수형 인코딩**은 연속함수라는 성질 덕분에 이웃한 t가 자연히 비슷한 벡터로 매핑되고, 본 적 없는 t에도 매끄럽게 대응한다.

### Sinusoidal time embedding

$$PE(t, 2i) = \sin\left(\frac{t}{10000^{2i/d}}\right), \quad PE(t, 2i+1) = \cos\left(\frac{t}{10000^{2i/d}}\right)$$

$i$는 벡터를 채우는 (sin, cos) 쌍의 인덱스로, $i$가 커질수록 분모가 커져 더 느리게 진동하는 성분이 된다 — 여러 "속도가 다른 시계 바늘"을 조합해 t 하나를 표현하는 구조(sin 하나만으로는 주기성 때문에 서로 다른 t가 같은 값이 될 수 있고, 표현력도 부족해 부적합). $10000$은 이론적으로 유도된 값이 아니라 원 Transformer 논문의 설계 상수로, 우리가 다루는 t 범위(0~999)에서 가장 느린 성분도 충분히 완만하게 움직이도록 잡은 값이다. sin, cos 함수 자체의 정의역은 모든 실수이며, 실제로 함수에 들어가는 입력값(t/분모)만 우리 문제 조건(t=0~999)에 의해 좁은 범위로 제한된다.

벡터 "안"에서 인접한 자리(예: 0번=sin, 1번=cos)끼리는 서로 다른 함수·주파수를 쓰므로 매끄러울 필요가 없다. 매끄러움이 성립하는 축은 "같은 자리에서 t가 바뀔 때"이며, 이 축에서의 연속성이 모든 자리에 걸쳐 성립하기 때문에 벡터 전체(64차원)로 봐도 이웃한 t끼리 비슷해진다.

```python
class TimeEmbedding(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model

    def forward(self, t):
        device = t.device
        half_dim = self.d_model // 2
        i = torch.arange(half_dim, device=device)
        freqs = 1.0 / (10000 ** (2 * i / self.d_model))

        angles = t[:, None].float() * freqs[None, :]

        embedding = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        return embedding
```

이 모듈은 `nn.Parameter`가 없어 학습되지 않는 고정 함수다 — mini-gpt의 위치 임베딩(학습되는 룩업 테이블)과 다른 지점. 실전에서는 이 고정 벡터를 만든 뒤 별도의 학습 가능한 MLP(`Linear → 활성화 → Linear`)에 통과시켜 모델이 필요한 형태로 가공하는 2단계 구조를 쓴다.

**검증**: t=0을 넣으면 이론상 모든 각도가 0이 되어 sin 파트(앞 32칸) 전부 0, cos 파트(뒤 32칸) 전부 1이 나와야 하는데 실제로 정확히 일치했다. t=500과 t=501(이웃)의 코사인 유사도는 0.9662, t=500과 t=999(멀리 떨어짐)는 0.1703으로, "가까운 t끼리는 벡터가 비슷하고 먼 t끼리는 다르다"는 의도한 성질을 직접 확인했다.

## 3. 노이즈 예측 모델 — U-Net

### 왜 U-Net인가

노이즈 예측 모델의 입력($x_t$, `(batch,1,28,28)`)과 출력(예측한 $\epsilon$)은 shape이 완전히 같아야 한다 — `add_noise`에서 `torch.randn_like(x0)`로 만들었던 노이즈가 원본과 동일한 shape이었기 때문. 지금까지 다룬 분류·회귀 CNN은 출력이 입력보다 훨씬 작게 압축되는 구조였지만, 여기서는 "이미지 크기를 유지한 채 통과시키는" 구조가 필요하다.

같은 3×3 필터라도 공간 크기를 다운샘플링(MaxPooling 등으로 축소)한 뒤에 적용하면, 원본 기준으로는 훨씬 넓은 영역(예: 14×14로 한 번 줄인 뒤의 3×3은 원본 28×28 기준 6×6에 해당)을 보는 효과가 생긴다. 이걸 반복해 좁은 영역만 보던 필터가 이미지 전체의 큰 문맥(지금 그리고 있는 게 3인지 8인지)을 파악할 수 있게 된다. 다만 다운샘플링(MaxPooling)은 세밀한 디테일을 버리는 손실 압축이라, 이후 업샘플링만으로는 그 디테일이 저절로 복원되지 않는다.

**Skip connection**으로 이 문제를 해결한다: 디테일을 잃기 전(예: 28×28, 14×14였을 때)의 특징맵을 따로 저장해두고, 업샘플링 경로가 같은 크기로 돌아왔을 때 채널 축으로 이어붙인다(concat). concat 자체는 두 정보를 훼손 없이 나란히 늘어놓기만 하고, 실제 "조합"은 그 뒤에 오는 학습 가능한 Conv층이 담당한다. mini-gpt의 잔차 연결과 형태는 비슷하지만(둘 다 "지름길"을 만든다) 목적은 다르다 — 잔차 연결은 기울기 소실 방지가 주 목적이고, skip connection은 손실된 공간적 디테일 보존이 주 목적이다.

다운샘플링 경로에서는 관례적으로 공간 크기를 줄이는 대신 채널 수를 늘린다(1→32→64→128) — 해상도를 줄여 위치 정보가 뭉개지는 만큼, 채널(패턴의 다양성)을 늘려 정보량을 보완하는 설계. 이 채널 수 자체는 필연이 아니라 하이퍼파라미터로, 폭/깊이가 문제마다 다르게 최적이었던 이전 프로젝트들과 같은 성격이다.

### Time embedding을 특징맵에 결합하기

Time embedding(`(batch, d_model)`, 공간 정보 없는 벡터)과 특징맵(`(batch, channels, H, W)`, 공간 정보 있는 이미지)은 shape이 달라 그냥 더할 수 없다. `nn.Linear(d_model, out_channels)`로 time embedding을 그 블록의 채널 수에 맞게 변환한 뒤, `(batch, channels, 1, 1)`로 shape을 바꿔 브로드캐스팅으로 더한다 — 채널 축으로는(학습된 Linear가 채널마다 다르게 변환하므로) 서로 다른 시간 정보가, 같은 채널 내 공간 축(H, W)으로는 동일한 시간 정보가 모든 위치에 복제되어 더해진다. `add_noise`에서 스칼라 $\bar\alpha_t$를 이미지 전체에 브로드캐스팅으로 곱했던 것과 같은 도구.

```python
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_dim):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_channels)
        self.activation = nn.ReLU()

    def forward(self, x, t_emb):
        h = self.conv(x)
        t = self.time_proj(t_emb)
        t = t[:, :, None, None]
        h = h + t
        h = self.activation(h)
        return h
```

`padding=1`(3×3 필터 기준 `(kernel_size-1)/2`)로 Conv 자체에서는 공간 크기가 줄지 않게 고정한다 — 크기 변화는 오직 MaxPool/Upsample이 담당하고 Conv는 특징 추출만 담당하도록 역할을 분리해, 나중에 skip connection에서 크기가 정확히 맞물리게 한다. (`activation`은 초기 버전엔 빠져 있었고, 이 누락이 5장에서 다루는 핵심 버그였다. 아래는 최종 수정된 버전.)

### 전체 구조 조립

```python
class UNet(nn.Module):
    def __init__(self, time_dim=64, channels=(32, 64, 128)):
        super().__init__()
        self.time_embedding = TimeEmbedding(time_dim)

        c1, c2, c3 = channels

        self.down1 = ConvBlock(1, c1, time_dim)
        self.down2 = ConvBlock(c1, c2, time_dim)
        self.bottleneck = ConvBlock(c2, c3, time_dim)

        self.up1 = ConvBlock(c3 + c2, c2, time_dim)
        self.up2 = ConvBlock(c2 + c1, c1, time_dim)

        self.pool = nn.MaxPool2d(2)
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')

        self.out_conv = nn.Conv2d(c1, 1, kernel_size=1)

    def forward(self, x, t):
        t_emb = self.time_embedding(t)

        skip1 = self.down1(x, t_emb)
        x = self.pool(skip1)

        skip2 = self.down2(x, t_emb)
        x = self.pool(skip2)

        x = self.bottleneck(x, t_emb)

        x = self.upsample(x)
        x = torch.cat([x, skip2], dim=1)
        x = self.up1(x, t_emb)

        x = self.upsample(x)
        x = torch.cat([x, skip1], dim=1)
        x = self.up2(x, t_emb)

        return self.out_conv(x)
```

`pool`(MaxPool2d)과 `upsample`(Upsample)은 학습 파라미터가 없는 고정 규칙이라 ReLU처럼 여러 지점에서 하나를 재사용해도 무방하다. `up1`, `up2`의 입력 채널이 각각 `c3+c2`, `c2+c1`인 이유는 upsample된 이전 단계 출력과 skip으로 가져온 대응 단계 출력을 `torch.cat([..., dim=1])`(채널 축)으로 이어붙이기 때문 — concat은 두 채널 집합을 그대로 이어붙일 뿐(값은 안 섞임), 조합은 그 뒤 Conv가 학습으로 담당한다. 업샘플링은 `mode='nearest'`로, 각 픽셀을 가장 가까운 값으로 그대로 복제해 2×2로 확대하는 가장 단순한 방식을 썼다 — 확대 직후 이어지는 ConvBlock이 뭉툭한 결과를 보정하도록 학습되므로 실전에서도 무난히 쓰인다. (`channels` 인자는 5장의 채널 수 실험을 위해 나중에 추가한 것 — 기본값이 원래 하드코딩된 값과 동일해 이전 코드와 호환된다.)

**검증**: `x=(2,1,28,28)`, `t=[100,500]`을 입력했을 때 다운샘플링 경로에서 `skip1=(2,32,28,28)`, `skip2=(2,64,14,14)`, bottleneck 출력 `(2,128,7,7)`까지 예상대로 나왔고, 최종 출력도 `(2,1,28,28)`로 입력과 정확히 같은 shape이 나와 U-Net 전체 구조(다운샘플링 → bottleneck → 업샘플링 + skip connection)가 의도대로 작동함을 확인했다.

### 배치별로 다른 t — shape 브로드캐스팅 디버깅

학습 시 배치 안 각 이미지가 서로 다른 t를 갖도록(`torch.randint(0, T, (batch_size,))`) 해야 한다 — mini-gpt의 `get_batch`가 배치 안 각 시퀀스마다 코퍼스 안에서 무작위 위치를 뽑았던 것과 같은 원리로, 한 스텝의 배치 자체가 다양한 노이즈 강도를 골고루 대표해야 안정적인 평균 기울기가 나온다.

이때 `add_noise`에서 `alpha_bars[t]`의 shape이 `(batch,)`가 되는데, 이를 그대로 `(batch,1,28,28)`인 `x0`에 곱하면 `RuntimeError: size of tensor a (4) must match ... at dimension 3`가 발생한다. 브로드캐스팅은 뒤에서부터 차원을 정렬하는데, `(batch,)`의 유일한 축이 `x0`의 마지막 축(너비)과 정렬되어버려 배치 수(4)와 너비(28)가 충돌하기 때문이다. `alpha_bar_t[:, None, None, None]`로 `(batch,1,1,1)`을 만들어 배치 축을 명시적으로 맨 앞에 고정해야, 배치마다 다른 값이 해당 이미지 전체(채널×높이×너비)에 스칼라로 브로드캐스팅된다.

### 초기 loss 검증 — 잘못된 가정 발견

mini-gpt에서 초기화 직후 loss를 이론적 하한(log(vocab_size))과 비교했던 것처럼, MSE loss도 초기 검증이 가능하다. $\hat\epsilon$과 $\epsilon$이 둘 다 분산 1인 독립 확률변수라면 $Var(\hat\epsilon-\epsilon) = Var(\hat\epsilon)+Var(\epsilon) = 2$이므로(분산 덧셈 법칙은 뺄셈에도 성립 — $Var(-Y)=(-1)^2Var(Y)=Var(Y)$), 초기 loss가 대략 2 근처일 것으로 예상했다.

20회 반복(매번 새로 초기화한 모델) 결과 평균 1.118(SE 0.097)로 이론값 2와 뚜렷이 달랐다. 한 번의 결과가 아니라 반복 검증으로 확인했으므로 우연이 아니라고 판단하고, 원인을 추적했다: `noise.std()`는 예상대로 1.01이었지만 `predicted_noise.std()`는 0.14~0.21로 훨씬 작았다 — "모델 출력도 분산 1일 것"이라는 가정 자체가 틀렸던 것.

`UNet.forward`를 단계별로 풀어 각 층 통과 후 표준편차를 직접 찍어보니, `down1→down2→bottleneck` 구간은 완만히 감소(1.02→0.53)했지만 마지막 `out_conv`(32채널→1채널, 1×1 conv)에서 급격히 줄어들었다(0.59→0.12). 32개 채널을 가중합으로 1개로 합치는 과정에서, 서로 다른 부호의 값들이 상쇄되며 분산이 크게 줄어드는 것으로 해석했다. 실측된 $\hat\epsilon$ 분산(≈0.135²≈0.018)을 그대로 대입하면 $Var(\hat\epsilon-\epsilon)\approx 0.018+1.012\approx 1.03$으로, 실제 관찰된 loss(1.12~1.28대)와 훨씬 가깝게 맞아떨어졌다 — 코드나 공식이 아니라 "모델 출력도 분산 1"이라는 가정 자체가 부정확했던 것으로 결론지었다. PyTorch 기본 초기화(Kaiming 계열)는 분산 1을 유지하도록 설계된 게 아니라 다층을 거쳐도 값이 폭발/소실하지 않게 설계된 것이라, 여러 층과 채널 병합을 거치며 출력 스케일이 작아지는 것은 버그가 아니라 자연스러운 현상으로 판단했다(완전히 불가능한 값이나 매 실행 동일한 값처럼 버그를 시사하는 신호는 없었음).

*이 진단 당시엔 활성화 함수가 누락된 상태였다는 것을 5장에서 뒤늦게 발견했다 — 분산이 작아지는 현상 자체는 여러 층·채널 병합을 거치며 자연스럽게 나타날 수 있는 것이라 이 결론이 틀린 것은 아니지만, 그 축소 폭이 정상 범위보다 훨씬 컸던 근본 원인은 따로 있었던 셈이다.*

## 4. 학습 루프

```python
from torch.utils.data import DataLoader

train_dataset = torchvision.datasets.MNIST(root='./data', train=True, download=True,
    transform=torchvision.transforms.ToTensor())
train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)

model = UNet()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
num_epochs = 5

for epoch in range(num_epochs):
    epoch_losses = []
    for x0_batch, _ in train_loader:
        x0_batch = x0_batch * 2 - 1

        batch_size = x0_batch.shape[0]
        t = torch.randint(0, T, (batch_size,))

        xt, noise = add_noise(x0_batch, t, alpha_bars)
        predicted_noise = model(xt, t)
        loss = torch.nn.functional.mse_loss(predicted_noise, noise)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_losses.append(loss.item())

    avg_loss = sum(epoch_losses) / len(epoch_losses)
    print(f"epoch {epoch}: avg loss {avg_loss:.4f}")
```

라벨(숫자가 몇인지)은 완전히 버린다(`for x0_batch, _ in train_loader`) — Diffusion은 조건 없이 "MNIST 이미지 분포 자체"를 배우는 것이라 어떤 숫자인지는 필요 없다. 이는 나중에 생성 시 "원하는 숫자를 지정해서 만들기"가 불가능하고 무작위로 숫자 하나가 나온다는 제약으로 이어진다(조건부 생성을 하려면 라벨을 time embedding처럼 별도로 모델에 입력해야 하는데, 이는 추후 확장 과제).

MSE는 회귀 문제(각 픽셀의 노이즈 값이라는 연속값을 맞히는 문제)에 쓰는 손실함수로, CrossEntropy(카테고리 분류)와는 다른 문제 유형이라는 점을 재확인했다. `torch.nn.functional.mse_loss`는 오차의 제곱 평균을 내며(house-price 프로젝트의 회귀 손실과 동일), 이상치에 덜 민감한 대안으로 MAE(L1Loss)나 Huber Loss(SmoothL1Loss)가 있다는 것도 정리했다.

### 디버깅 사례: epoch당 loss를 "마지막 배치"만으로 기록

처음엔 epoch 루프가 끝난 시점의 `loss` 변수를 그대로 출력했는데, 이는 그 epoch의 **마지막 배치 하나**의 값일 뿐이라 배치 간 노이즈(t가 우연히 어려운 조합으로 몰리는 등)에 휘둘려 5 epoch 동안 감소하다 갑자기 증가하는 것처럼 보였다(0.1464→0.1251→0.1668). mini-gpt의 `estimate_loss()`처럼 epoch 안의 모든 배치 loss를 리스트에 모아 평균을 내자(0.1823→0.1468→...→0.1366) 꾸준한 감소 추세가 명확히 드러났다 — 미니배치 학습에서 배치 하나의 값이 아니라 여러 배치의 평균으로 판단해야 한다는 원칙이 loss 로깅에도 그대로 적용됨을 재확인했다.

### 결과

5 epoch 학습 결과 avg loss가 0.1823 → 0.1468 → 0.1410 → 0.1392 → 0.1366으로 꾸준히 감소(감소폭 자체는 점점 줄어드는 전형적인 수렴 패턴). 절대값의 좋고 나쁨은 아직 판단하기 이르고, 다음 단계인 샘플링(생성)에서 실제로 그럴듯한 숫자 이미지가 나오는지가 더 직접적인 검증이 될 것.

## 5. Reverse Process — 샘플링 (DDPM)

### 왜 forward를 직접 뒤집을 수 없는가

forward 한 스텝 정의 $x_t = \sqrt{\alpha_t}x_{t-1} + \sqrt{\beta_t}\epsilon_t$를 $x_{t-1}$에 대해 그대로 풀면:

$$x_{t-1} = \frac{x_t - \sqrt{\beta_t}\epsilon_t}{\sqrt{\alpha_t}}$$

문제는 여기 필요한 $\epsilon_t$(한 스텝짜리 노이즈)가, 모델이 예측하는 $\hat\epsilon$($x_0\to x_t$ 누적 노이즈)과 다른 대상이라 대입할 수 없다는 것이다. $\epsilon_t$를 직접 다른 방식으로 구하려는 시도도 막힌다 — $\epsilon_t$를 정의하려면 $x_{t-1}$을 먼저 알아야 하는데, $x_{t-1}$이 바로 우리가 구하려는 대상이라 순환 논리에 빠진다.

더 근본적으로는, $x_t$와 $x_{t-1}$만의 관계식, $x_{t-1}$과 $x_0$만의 관계식을 나란히 놓고 봐도 미지수($\epsilon_t$, 그리고 $x_{t-1}\to x_0$ 사이의 노이즈)가 식의 개수보다 많아, $x_{t-1}$을 대수적으로 유일하게 결정할 수 없다. 즉 애초에 "$x_t$가 주어졌을 때 $x_{t-1}$이 정확히 하나로 정해진다"는 전제 자체가 성립하지 않는다 — forward process가 매 스텝 새로운 무작위 노이즈를 섞는 구조라서, 같은 $x_t$에 도달하는 경로($x_{t-1}$ 후보)가 원래 여러 개 있는 게 정상이다.

### 우회: $x_0$로 조건을 건 분포로 접근

정확한 값 대신, $x_t$와 $x_0$가 주어졌을 때 $x_{t-1}$이 어떤 **분포**를 따르는지($q(x_{t-1}\mid x_t,x_0)$)를 구하는 쪽으로 문제를 바꾼다. 생성 시점엔 진짜 $x_0$를 모르지만, $\hat\epsilon$과 $x_t$로 역산한 추정치 $\hat x_0$를 대신 쓴다:

$$\hat x_0 = \frac{x_t - \sqrt{1-\bar\alpha_t}\,\hat\epsilon}{\sqrt{\bar\alpha_t}}$$

이 유도 전체에서 근사가 들어가는 지점은 이 치환 하나뿐이다 — $q(x_{t-1}\mid x_t,x_0)$의 평균·분산 공식 자체는 forward 설계로부터 100% 정확하게 유도되는 수학적 사실이고, 그 공식의 $x_0$ 자리에 (모르는 진짜 값 대신) 모델의 추정치 $\hat x_0$를 대입하는 것만이 유일한 근사다.

### 베이즈 정리로 세팅

$q(x_{t-1}\mid x_t,x_0)$를 직접 정의한 적이 없어서, 이미 아는 두 분포(forward 한 스텝 정의, 점프 공식)를 베이즈 정리로 조합해서 역산한다:

$$q(x_{t-1}\mid x_t,x_0) = \frac{q(x_t\mid x_{t-1},x_0)\cdot q(x_{t-1}\mid x_0)}{q(x_t\mid x_0)}$$

forward가 마르코프 체인(직전 상태만 보고 다음 상태를 만듦)이라 $q(x_t\mid x_{t-1},x_0)=q(x_t\mid x_{t-1})$이 성립한다. 이 등식은 근사가 아니라 정확한 등식인데, 한 스텝 식에서 $x_t$를 결정하는 건 오직 $x_{t-1}$과 (과거와 완전히 독립적으로 새로 뽑히는) $\epsilon_t$뿐이라, $x_0$라는 정보가 $\epsilon_t$의 확률적 성질에 조금도 영향을 못 주기 때문이다(조건부 독립). 이 성질은 "미래를 볼 때 더 먼 과거가 무의미해진다"는 한 방향으로만 성립하며, 반대 방향($q(x_{t-1}\mid x_t,x_0)$에서 $x_0$를 빼는 것)에는 적용되지 않는다 — $x_0$는 오히려 $x_{t-1}$ 추정의 정확도를 실질적으로 높여주는 정보다.

분모 $q(x_t\mid x_0)$는 $x_{t-1}$을 포함하지 않으므로, "$x_{t-1}$의 함수로서 이 식이 어떤 모양인가"를 구하는 관점에서는 상수 취급되어 무시할 수 있다(정규화 상수의 일부로 흡수됨):

$$q(x_{t-1}\mid x_t,x_0) \propto N(x_t;\sqrt{\alpha_t}x_{t-1},\beta_t)\cdot N(x_{t-1};\sqrt{\bar\alpha_{t-1}}x_0,1-\bar\alpha_{t-1})$$

### 가우시안 곱셈 → 완전제곱식

가우시안 두 개를 곱하면 다시 가우시안이 된다는 성질(지수 부분을 $x_{t-1}$ 기준으로 전개해 완전제곱식으로 정리하면 확인됨)을 이용해, 두 지수를 더하고 $x_{t-1}$의 차수별로 정리한 뒤 계수를 맞추면:

$$\tilde\beta_t = \frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t, \qquad \tilde\mu_t(x_t,x_0) = \frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}x_t + \frac{\beta_t\sqrt{\bar\alpha_{t-1}}}{1-\bar\alpha_t}x_0$$

**검산**: $t=1$일 때 $\bar\alpha_0=1$이라 $\tilde\beta_1=0$ — $x_0$를 정확히 안다는 조건에서 $x_0$ 자신을 다시 추정하는 셈이니 불확실성이 없어야 맞는다.

### 실전에서 쓸 수 있는 형태로 — $x_0$를 $\hat\epsilon$으로 치환

$\hat x_0$ 식을 $\tilde\mu_t$에 대입하고 정리하면 ($\bar\alpha_t=\bar\alpha_{t-1}\alpha_t$ 관계로 다수 항이 상쇄됨):

$$\mu_\theta(x_t,t) = \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\hat\epsilon\right)$$

### 분산을 표현하기 위한 노이즈 추가

$\mu_\theta$만 쓰면 분포의 평균 하나만 반복해서 쓰는 셈이라, $x_{t-1}$이 원래 따라야 할 확률분포에서 실제로 "샘플링"하는 게 아니게 된다(다양성 소실). $x_{t-1}$이 실제로 $N(\mu_\theta,\tilde\beta_t)$라는 분포를 따르는 확률변수가 되려면, "$Y=a+bZ$이면 $N(a,b^2)$" 원리를 거꾸로 이용해 노이즈를 다시 더해야 한다:

$$x_{t-1} = \mu_\theta(x_t,t) + \sqrt{\tilde\beta_t}\,z, \qquad z\sim N(0,1)\ (t>1),\quad z=0\ (t=1)$$

이 노이즈는 모델의 예측 오차를 보정하는 게 아니라, forward process 설계 자체에서 나오는 $x_{t-1}$의 본질적인 불확실성(분산)을 표현하기 위한 것이다 — 모델이 완벽해도(즉 $\hat\epsilon=\epsilon$이라도) $\tilde\beta_t$는 0이 되지 않으므로 여전히 필요하다.

### 왜 $x_T \sim N(0,1)$에서 시작해도 되는가

forward 점프 공식 $x_T=\sqrt{\bar\alpha_T}x_0+\sqrt{1-\bar\alpha_T}\epsilon$에서, $\bar\alpha_T\approx 0$(1절에서 확인한 `alpha_bars[-1]=4.04e-05`)이므로 $x_T\approx\epsilon$. 즉 원본을 최대한 노이즈로 섞은 결과가 원본이 뭐였든 사실상 $N(0,1)$과 구별 불가능해지므로, 실제로 노이즈를 섞는 과정 없이 바로 $N(0,1)$에서 시작해도 등가다. 다만 이렇게 생성된 이미지가 "무작위로 아무 이미지나"가 아니라 "MNIST 숫자처럼 그럴듯한" 이미지가 되는 이유는, 순수 노이즈 자체에 정보가 있어서가 아니라, 매 스텝 $\hat\epsilon$을 빼는 계산이 모델이 학습 과정에서 흡수한 "MNIST 숫자다움"이라는 정보에 이끌려 진행되기 때문이다. 이 과정에서 $x_T$의 초기값이 다르면 최종적으로 다른 숫자가 나올 수 있다 — 이게 시드에 따라 매번 다른 결과가 나오는 이유이자, diffusion이 "특정 원본을 복원"하는 게 아니라 "학습된 분포에서 새로운 샘플을 뽑는" 생성 모델이라는 것을 보여준다.

### 샘플링 코드 구현

`noise_schedule.py`에 샘플링 전용 상수를 추가한다:

```python
alpha_bars_prev = torch.cat([torch.tensor([1.0]), alpha_bars[:-1]])
tilde_betas = (1 - alpha_bars_prev) / (1 - alpha_bars) * betas
```

`alpha_bars_prev`는 `alpha_bars`를 한 칸 뒤로 밀고 맨 앞에 정의상 $\bar\alpha_0=1$(빈 곱)을 채운 것 — `alpha_bars_prev[i]`가 정확히 $\bar\alpha_i$를 가리킨다. 검산 결과 `alpha_bars_prev[0]=1.0`, `tilde_betas[0]=0.0`으로 위 손계산과 일치했다.

`sampling.py`의 샘플링 함수:

```python
@torch.no_grad()
def sample(model, num_images=1, stop_t=0, device="cpu"):
    x = torch.randn(num_images, 1, 28, 28, device=device)

    alphas_d = alphas.to(device)
    alpha_bars_d = alpha_bars.to(device)
    betas_d = betas.to(device)
    tilde_betas_d = tilde_betas.to(device)

    for t in reversed(range(stop_t, T)):
        t_batch = torch.full((num_images,), t, dtype=torch.long, device=device)
        predicted_noise = model(x, t_batch)

        alpha_t = alphas_d[t]
        alpha_bar_t = alpha_bars_d[t]
        beta_t = betas_d[t]

        mu = (1 / torch.sqrt(alpha_t)) * (x - (beta_t / torch.sqrt(1 - alpha_bar_t)) * predicted_noise)

        if t > 0:
            z = torch.randn_like(x)
            sigma_t = torch.sqrt(tilde_betas_d[t])
            x = mu + sigma_t * z
        else:
            x = mu

    return x
```

$x_T\sim N(0,1)$에서 시작해 $t=T-1$부터 거꾸로 $\mu_\theta$ 공식과 노이즈 항을 적용하며 $x_0$까지 계산한다. 마지막 스텝($t=0$)은 이론상 $\tilde\beta_0=0$이라 노이즈 항을 생략(부동소수점 오차로 미세한 양수가 될 경우를 방어하는 관례이기도 함). `stop_t`는 중간 지점(예: $x_{100}$)에서 멈춰 결과를 확인할 수 있도록 추가한 인자로, 이 자체가 최종 완성본은 아니고 forward process 정의상 그 시점에 남아있는 게 정상인 노이즈를 포함한 중간 상태다. 스케줄 상수들은 루프 진입 전에 한 번만 `.to(device)`로 옮겨 매 스텝 반복 복사를 피했다(GPU 최적화).

### 초기 결과 — 애매한 품질

5 epoch 학습한 모델로 9장을 생성해보니, 완전한 노이즈는 아니지만 뚜렷한 숫자로 읽기도 어려운, 밝은 획이 대각선/곡선으로 지나가는 흐릿한 결과가 나왔다. 배경엔 자글자글한 노이즈도 남아있었다.

### 진단 1 — predicted_noise의 분산이 t에 따라 다르다

$\hat\epsilon$은 이론적으로 $\epsilon\sim N(0,1)$의 추정치이므로, 잘 학습됐다면 std가 1에 가까워야 한다. $t=0,250,500,750,999$ 각각에서 10회 반복 측정한 결과:

| t | predicted_noise std 평균 | 반복간 표준편차 |
|---|---|---|
| 0 | 0.2354 | 0.0041 |
| 250 | 0.8145 | 0.0026 |
| 500 | 1.0366 | 0.0014 |
| 750 | 1.0669 | 0.0025 |
| 999 | 1.0702 | 0.0022 |

$t$가 클 때(500 이상)는 이론값 1에 가까운 반면, $t$가 작을 때(특히 $t=0$)는 확연히 작다. 같은 방식으로 측정한 **진짜** `noise`의 std는 $t$와 무관하게 항상 1 근처(0.997~1.005)였다 — 문제는 "정답 자체가 작아서"가 아니라 "모델이 $t$가 작을 때만 보수적으로(작게) 예측한다"는 것.

**원인 추정**: $t$가 작을 때는 $x_t\approx x_0$(노이즈가 원본 신호에 거의 묻힘)라, 모델이 정확한 노이즈 방향·크기를 추론할 단서가 부족하다. MSE를 최소화하는 최적 전략은 $E[\epsilon\mid x_t]$를 예측하는 것인데, 단서가 부족할 때는 평균(0)에 가까운 값을 내는 게 손해를 줄이는 전략이 되어 이 현상이 나타난 것으로 보인다.

### 진단 2 — 이 문제가 최종 결과에 미치는 영향은 제한적

같은 시드로 시작해, `stop_t=0`(끝까지 감)과 `stop_t=100`(마지막 100스텝 생략)의 결과를 비교했다. 두 결과의 큰 구조(획의 위치·방향)는 거의 동일했고, 차이는 배경 노이즈·선명도 수준에 그쳤다. 즉 t=0 근처의 보수적 예측 문제는 실제로 존재하지만 최종 이미지의 구조를 결정하는 핵심 병목은 아니며, 큰 구조는 이미 t=100 이전에 대부분 결정된다는 것도 함께 확인됐다.

### 핵심 발견 — 활성화 함수 누락

`ConvBlock.forward`를 다시 보니 `conv` → 시간 정보 더하기 이후 활성화 함수가 전혀 없었다. 선형 연산만 쌓인 네트워크는 층이 몇 개든 수학적으로 하나의 선형변환과 동일하다는 원리(XOR 예제에서 확인)를 재확인하고, `nn.ReLU()`를 추가했다(3절의 최종 `ConvBlock` 코드에 이미 반영됨).

### 결과 — 극적인 개선

같은 20 epoch, 같은 채널 구성(32,64,128)으로 재학습:

| | loss (20 epoch 끝) |
|---|---|
| 활성화 함수 없음, 5 epoch | 0.1366 |
| 활성화 함수 없음, 20 epoch | 0.1287 (수확체감, epoch 6→7처럼 오히려 오르는 지점도 존재) |
| **ReLU 추가, 20 epoch** | **0.0289** |

활성화 함수 없음 대비 약 4.5배 개선. 이미지도 흐릿한 획 뭉치에서 2, 4, 5, 8, 0, 3, 6, 7처럼 읽을 수 있는 뚜렷한 숫자로 완전히 바뀌었다. `stop_t` 재비교에서도 이번엔 `stop_t=100`과 `stop_t=0` 사이에 배경 노이즈 차이가 뚜렷해져, 마지막 100스텝이 실질적인 디노이징 작업을 수행하고 있다는 것도 확인됐다(활성화 함수가 없던 이전 모델과 대비되는 지점).

### 채널 수 실험

활성화 함수 문제 해결 후, 남은 병목이 모델 용량(파라미터 수)인지 확인하기 위해 채널 구성을 비교했다. 기존(32,64,128) vs 2배(64,128,256)를 각 3회 반복 학습(20 epoch, 매번 가중치 새로 초기화)해 SE로 판단했다. `UNet`을 `channels` 인자를 받도록 리팩터링해서 코드 수정 없이 구성만 바꿔 실험할 수 있게 했다(3절 코드에 반영).

| 채널 구성 | run 0 | run 1 | run 2 | 평균 | 표준편차 | SE |
|---|---|---|---|---|---|---|
| (32,64,128) | 0.0294 | 0.0295 | 0.0286 | 0.0292 | 0.0004 | 0.0002 |
| (64,128,256) | 0.0283 | 0.0279 | 0.0280 | 0.0281 | 0.0002 | 0.0001 |

두 평균의 차이(0.0011)가 두 SE의 합(0.0003)의 약 3.7배로 통계적으로 유의미한 차이지만, 개선폭 자체는 약 3.8%로 활성화 함수 추가 때(4.5배)에 비해 훨씬 작다.

같은 시드로 두 모델의 샘플링 결과(9장씩)를 비교했다. 단, 이번엔 서로 다른 두 모델을 비교하는 것이라, 앞선 `stop_t` 실험(같은 모델의 중간 지점 비교)과 달리 같은 시드라도 초반 스텝부터 예측이 갈려 최종 결과(어떤 숫자가 나오는지)가 달라질 수 있다. 육안으로는 두 결과의 품질 차이가 뚜렷하지 않았고, 이는 정량적으로 확인한 3.8%라는 작은 개선폭과 일치하는 결과였다.

**결론**: 채널 수 증가는 통계적으로 유의미하지만 활성화 함수만큼 결정적인 병목은 아니었다. 깊이(down/up 단계 수) 실험은 다음 과제로 남긴다.

### GPU 학습 전환

PyTorch 연산은 관련된 모든 텐서가 같은 device 위에 있어야 한다. 모델, 입력 데이터, 중간에 새로 생성되는 텐서까지 전부 맞춰야 했다.

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

- 모델: `UNet(channels=channels).to(device)`
- 배치 데이터: 매 배치 `x0_batch.to(device)`, `t = torch.randint(..., device=device)`
- `add_noise` 내부의 `torch.randn_like(x0)`는 입력 텐서의 device를 자동 상속하므로 별도 수정 불필요(반면 `torch.randn(...)`처럼 참조할 기존 텐서가 없는 경우는 `device=device`를 직접 지정해야 함)

**트러블슈팅 사례**:

- **인덱싱 device 불일치**: `alpha_bars[t]`에서 `RuntimeError: indices should be either on cpu or on the same device as the indexed tensor` — `t`는 GPU에 있는데 `alpha_bars`는 CPU에 남아있어서 발생. `noise_schedule.py`에서 만들어지는 스케줄 상수들은 `randn_like`처럼 자동으로 device를 상속하지 않는, 이미 만들어져 고정된 텐서라는 게 원인이었다.
- **UnboundLocalError**: 함수 안에서 `alpha_bars = alpha_bars.to(device)`처럼 전역 변수와 같은 이름에 재할당하면, 파이썬이 함수 전체에서 그 이름을 지역변수로 취급해버려 같은 줄 우변의 `alpha_bars`(전역값)조차 "아직 할당 안 된 지역변수"로 해석되어 에러가 났다. `.to(device)` 변환을 함수 밖(또는 루프 진입 전)에서 한 번만 수행하도록 고쳐 해결했다.
- **시각화 시 `.cpu()` 필요**: matplotlib은 GPU 텐서를 직접 못 읽으므로 `img = x[i,0].detach().cpu()`로 CPU에 복사해와야 했다.
- **저장된 가중치 로드 시 `map_location`**: CPU에서 저장한 모델을 GPU 환경에서 불러올 때는 `torch.load(..., map_location=device)`로 장치를 명시해야 했다.
- **`train.py`를 다른 파일에서 import할 때 재학습이 실행됨**: `from train import train_loader`처럼 import하면 파이썬이 그 파일 전체를 한 번 실행하는데, 학습 루프가 `if __name__ == "__main__":`으로 감싸져 있지 않으면 학습이 재실행돼버렸다. 재사용할 변수(`train_loader` 등)는 `if` 밖에, 실제 학습 실행과 `torch.save`는 `if` 안에 두도록 구조를 고쳐 해결했다.

## 종합 비교표

| 변경 사항 | 조건 | 최종 loss (20 epoch) | 개선폭 |
|---|---|---|---|
| 기준(활성화 함수 없음) | 채널 (32,64,128), 5 epoch | 0.1366 | - |
| epoch 5→20 | 활성화 함수 없음, 채널 (32,64,128) | 0.1287 | 약 6% (수확체감) |
| **활성화 함수 추가** | 채널 (32,64,128), 20 epoch | **0.0289** | **약 4.5배** |
| 채널 수 2배 | ReLU 있음, 20 epoch, 3회 평균 | 0.0292 → 0.0281 | 약 3.8% |

**핵심 교훈**: epoch을 늘리거나 파라미터(채널)를 늘리는 "양적 확장"은 수확체감이 뚜렷했던 반면, 모델 구조 자체의 결함(비선형 부재)을 고치는 "질적 수정"이 압도적으로 큰 효과를 냈다. 이건 다른 프로젝트에서 "구조 복잡화가 항상 성능 향상으로 이어지지 않는다"고 확인했던 것의 반대 방향 사례이기도 하다 — 복잡화가 무의미했던 게 아니라, 애초에 표현력 자체가 막혀 있어서 무엇을 늘려도 소용없었던 경우.

## 정성적 분석 — 진단 과정에서 발견한 한계

- **t=0 근처 보수적 예측**: 노이즈가 원본 신호에 거의 묻히는 구간에서, 모델이 MSE 최적화 관점에서 "안전한(0에 가까운)" 예측을 내는 경향. 최종 이미지 구조에는 큰 영향이 없었지만 표면적 노이즈·선명도에는 기여하는 것으로 보인다(활성화 함수 추가 후에는 이 마지막 구간이 실질적인 디노이징 역할을 하는 것으로 바뀜 — stop_t 비교로 확인).
- **채널 수 증가의 한계**: 통계적으로 유의미해도 육안으로 체감하기 어려운 수준의 개선 — 파라미터 수보다 활성화 함수 유무 같은 "질적" 요인이 이 문제의 핵심 병목이었음을 시사한다.

## 6. epoch 확장 실험 (50 epoch)

채널 (64,128,256) 고정, 1회 실행으로 50 epoch까지 학습해 20 epoch 이후로도 수확체감이 이어지는지 확인했다.

| 구간 | epoch | loss 범위 | 감소폭 |
|---|---|---|---|
| 초반 급감 | 0→5 | 0.1130 → 0.0335 | -0.0795 |
| 완만한 감소 | 5→20 | 0.0335 → 0.0272 | -0.0063 |
| 거의 정체 | 20→49 | 0.0272 → 0.0261 | -0.0011 |

20~49 구간(29 epoch)의 감소폭은 처음 5 epoch 동안의 감소량 대비 약 1.4%에 불과했고, 그 안에서도 단조 감소가 아니라 노이즈 수준으로 오르내리는 패턴이었다(예: epoch 38→39는 오히려 상승). 20 epoch 지점 loss(0.0272)도 지난 채널 실험의 (64,128,256) 20 epoch 평균(0.0281, 3회 반복)과 비슷한 범위였다.

50 epoch 학습한 모델로 9장을 샘플링해 육안으로도 확인했다 — 대부분 뚜렷하게 읽을 수 있는 숫자(1, 3, 5, 7 등)가 나왔지만, 이전 세션에서 확인했던 20 epoch 결과와 비교해 확연히 다른 수준의 개선은 느껴지지 않았다(정확한 20 epoch 체크포인트가 이번 실행 과정에서 덮어써져 직접 대조는 못 했고, 기억 비교에 의존).

**결론**: loss 곡선과 이미지 품질 모두 "20 epoch 정도면 이 구조·데이터 조합에서는 사실상 수렴에 가깝다"는 같은 방향을 가리켰다. epoch을 더 늘리는 것은 시간 대비 효율이 낮다고 판단, 이후 실험은 20 epoch 기준으로 진행하는 것이 합리적.

*시행착오: 학습을 GPU로 재실행하면서 저장 파일명을 헷갈려, 지난 채널 실험 때 저장해둔 진짜 20 epoch 체크포인트가 덮어써졌다. 같은 파일명(`unet_mnist.pt`, `unet_mnist_large.pt` 등)을 재사용할 때는 실험마다 구분되는 이름을 쓰거나, 최소한 덮어쓰기 전에 확인하는 습관이 필요하다는 걸 재확인했다.*

## 7. Fashion-MNIST로 확장

MNIST(단순한 선 그림)와 달리 질감·음영이 있는 Fashion-MNIST(티셔츠, 바지, 신발 등)에서, 지금까지 확인한 병목(활성화 함수)과 구조 실험 결과(채널 수 효과)가 그대로 재현되는지, 데이터가 복잡해지면 무엇이 달라지는지 검증했다. 같은 28×28 흑백 shape이라 `noise_schedule.py`, `model.py`, `sampling.py`는 그대로 재사용하고, `train_fashion.py`(데이터셋을 `torchvision.datasets.FashionMNIST`로 교체, 체크포인트는 `unet_fashion.pt`로 별도 저장)만 새로 만들었다.

### epoch 확장 실험 — MNIST와 다른 수렴 패턴

채널 (64,128,256) 고정, 100 epoch까지 학습해 수렴 여부를 확인했다.

| 구간 | loss 범위 | 감소폭 |
|---|---|---|
| 0→20 | 0.1374 → 0.0454 | -0.0920 |
| 20→50 | 0.0454 → 0.0423 | -0.0031 |
| 50→99 | 0.0423 → 0.0419 | -0.0004 |

50~99 구간은 사실상 평평해 대략 50~60 epoch 근처가 진짜 수렴점으로 보인다. MNIST(같은 채널, 50 epoch 수렴 후 0.0261)와 비교하면, Fashion-MNIST는 2배 더 오래 학습시켜도 도달하는 바닥이 약 60% 더 높다(0.041~0.042대) — 단순히 덜 학습해서가 아니라, 이 문제 자체가 본질적으로 더 어렵다는 걸 보여준다. digits-classifier에서 Fashion-MNIST로 확장했을 때 "이미지가 복잡할수록 어려워진다"고 확인했던 것과 같은 결.

### 100 epoch 모델 샘플링 결과

9장 생성 결과, 운동화·바지·가방 실루엣 등 형태만으로 카테고리를 알아볼 수 있는 수준까지 나왔다. 다만 MNIST(깔끔한 흰 선/검은 배경)와 달리 Fashion-MNIST 원본 자체가 회색조 질감을 담고 있어서, 생성 결과의 자글자글한 패턴이 "노이즈 제거가 덜 된 아티팩트"인지 "원래 질감을 표현하려는 디테일"인지 1장만으로는 구분하기 어렵다는 한계가 있었다(진짜 데이터와의 정량적 비교는 다음 과제로 남김).

### 채널 수 실험 — MNIST와 같은 방식으로 재검증

기존(32,64,128) vs 2배(64,128,256), 각 3회 반복, 이번엔 60 epoch(Fashion-MNIST의 실제 수렴점 근처) 기준으로 비교했다.

| 채널 구성 | run 0 | run 1 | run 2 | 평균 | 표준편차 | SE |
|---|---|---|---|---|---|---|
| (32,64,128) | 0.0444 | 0.0438 | 0.0437 | 0.0440 | 0.0003 | 0.0002 |
| (64,128,256) | - | - | 0.0424 | 0.0425 | 0.0002 | 0.0001 |

두 평균의 차이(0.0015)가 SE 합(0.0003)의 5배로 통계적으로 유의미. MNIST 채널 실험(20 epoch, 개선율 약 3.8%)과 상대적 개선율(약 3.4%)을 비교해보면 거의 비슷한 수준이었다 — 즉 Fashion-MNIST가 어려운 근본 원인은 "채널(파라미터) 부족"이 아니라, 애초에 더 오래 학습해야 도달하는 더 높은 loss 바닥 자체에 있다는 걸 뒷받침한다.

### 시행착오 — 인터랙티브 커널에 남은 옛날 함수 정의

`# %%` 셀 단위 실행 환경(Python Interactive Window)에서, `train_once`의 `num_epochs` 기본값을 20에서 60으로 고친 뒤 함수 정의 셀을 다시 실행하지 않고 아래쪽 실행 셀만 재실행하자, 커널이 예전(20 epoch 시절) 함수를 그대로 쓰고 있어 엉뚱한 결과(MNIST 20 epoch 결과와 거의 동일한 값)가 나왔다. "이미 검증된 다른 조건의 결과와 너무 정확히 일치하는 값"이 나온 것 자체를 이상 신호로 받아들여 추적했고, 커널을 재시작해 위에서부터 순서대로 재실행하니 해결됐다 — 코드 텍스트가 최신이어도 실행 중인 커널의 상태는 그와 다를 수 있다는 걸 확인한 사례. `.gitignore`나 `seed` 관련 숨은 기본값 문제처럼, "코드만 봐서는 안 드러나는 실행 환경의 상태"가 결과를 왜곡할 수 있다는 원칙이 여기서도 적용됐다.

## 다음에 해보고 싶은 것

- 진짜 Fashion-MNIST 데이터와 생성 결과를 나란히 비교해, 질감의 "그레인"이 정상 범위인지 정량적으로 확인
- 깊이(down/up 단계 수) 실험 — 28×28에서 7→3.5 홀수 크기 문제가 여전히 남아있어, 패딩 등으로 해결하거나 더 큰 이미지 데이터셋으로 넘어갈 때 다시 다루기로 함
- 컬러 이미지로 확장 (CIFAR-10 등) — 채널 축이 하나 더 늘어나는 문제까지 포함해 비교
- GAN 등 다른 생성 모델 계열과의 비교
- 체크포인트/실험 스크립트 파일명 관례 정리, 인터랙티브 커널 사용 시 "정의 셀 재실행" 습관화