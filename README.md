# Botanical Point-Lines

Цэвэр математик функцээр үүсгэсэн 3D цэцгүүд. Цэцэг бүр 160,000 гэрэлтэх цэгээс бүтнэ. Зураг огт ашиглаагүй.

Цэцгүүд: Lily, Rose, Spider Lily, Sunflower, Lavender, Hydrangea, Mixed Bouquet.

- 360° эргэлт: чирж эргүүлнэ, scroll-оор zoom хийнэ
- Аажмаар дэлбээлэх animation (Space)
- Нэг цэцгээс нөгөө рүү хувирах morph (1–7, эсвэл "Аялал" / T)
- Mouse ойртоход цэгүүд сарниж, буцаад нийлнэ
- Glow ба bloom эффект

## Вэб

`index.html` нь ганц файл, WebGL2 ашиглана, гаднаас юу ч татахгүй. Браузерт шууд нээгдэнэ.
`?flower=rose` гэх мэтээр эхлэх цэцгийг сонгоно.

## Lilium Orientalis (`lily.html`)

Нэг сараана цэцэг торон бүтэцтэй гурван шатаар ургана: иш ба навч → дэлбээ нээгдэх → өнгө, толбо, тоос.
Three.js ашиглана. `?t=12` гэж бичвэл тухайн секундээс эхэлнэ, R эсвэл Space дарвал эхнээс нь дахин эхэлнэ.

## Python (GPU цонх)

```bash
cd python
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python studio.py              # цонх нээнэ
.venv/bin/python studio.py --shots out  # тест зургуудыг PNG болгоно
```
