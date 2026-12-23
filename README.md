# RunPod Serverless — Hunyuan3D 2.1 (PBR) + FLUX.1-schnell

Worker Serverless para o RunPod que gera assets 3D (`.glb` com texturas PBR: Albedo, Roughness, Metallic) a partir de **texto** ou **imagem**.

## Payload de exemplo (`run-endpoint` / `runsync-endpoint`)

### Texto → Imagem → 3D PBR
```json
{
  "input": {
    "prompt": "medieval wooden barrel with iron bands, stylized game prop",
    "paint": true,
    "target_faces": 15000,
    "name": "medieval_barrel"
  }
}
```

### Imagem → 3D PBR
```json
{
  "input": {
    "image_url": "https://exemplo.com/objeto.png",
    "paint": true,
    "texture_resolution": 512,
    "name": "meu_asset"
  }
}
```

## Variáveis de ambiente opcionais (Upload automático pro Backblaze B2)
Se configuradas no endpoint do RunPod, o worker sobe o `.glb` + `preview.png` direto pro seu bucket e retorna `glb_key` + `glb_url` (presigned URL de 24h) em vez de base64 inline:
- `B2_BUCKET` (ex.: `assets-alexandre`)
- `B2_ENDPOINT` (ex.: `s3.us-east-005.backblazeb2.com`)
- `B2_KEY_ID`
- `B2_APP_KEY`
- `B2_OUTPUT_PREFIX` (padrão: `generated_3d`)

## GPU recomendada no RunPod Serverless
- **1ª opção:** `AMPERE_48` (`NVIDIA A40`, 48 GB VRAM — ~\$1,22/h, cabe FLUX.1-schnell + Hunyuan3D 2.1 PBR sem OOM)
- **2ª opção:** `ADA_24` (`RTX 4090`, 24 GB VRAM)
- **Network Volume recomendado:** 40 GB montado em `/runpod-volume` (cacheia os pesos em `/runpod-volume/hf_cache` para evitar baixar ~25 GB do HuggingFace a cada cold start).
