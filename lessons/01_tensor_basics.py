import torch

# 1. 지금 사용 가능한 장치(device) 확인
if torch.backends.mps.is_available():
    device = torch.device("mps")   # 맥 GPU (Apple Silicon)
elif torch.cuda.is_available():
    device = torch.device("cuda")  # 엔비디아 GPU (윈도우/리눅스용)
else:
    device = torch.device("cpu")   # GPU 없으면 CPU로

print(f"사용할 장치: {device}")

# 2. 텐서 생성 (기본적으로 CPU에 생성됨)
x = torch.rand(3, 3)
print("생성 위치:", x.device)   # cpu

# 3. GPU(MPS)로 보내기
x = x.to(device)
print("이동 후 위치:", x.device)   # mps:0

# 4. GPU에서 연산 수행 (행렬곱)
y = torch.rand(3, 3).to(device)
z = torch.matmul(x, y)
print("연산 결과:\n", z)
print("결과가 위치한 장치:", z.device)