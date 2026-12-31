# ค้อน กระดาษ กรรไกร ผ่านเว็บแคม

ยกมือให้กล้องดู แล้วโปรแกรมทายว่าเป็นค้อน กระดาษ หรือกรรไกร ใช้ฉากหลังแบบไหนก็ได้
โมเดลทั้งสองตัว **เทรนจากศูนย์ (train from scratch)** ไม่ใช้น้ำหนักสำเร็จรูปเลย และประมวลผลในเครื่องทั้งหมด

## วิธีใช้

**ครั้งแรก** ติดตั้งก่อน (ต้องมี Python 3.14 บน Windows) เปิด terminal ในโฟลเดอร์นี้แล้วรัน

```
py -3.14 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**ติดตั้งแล้ว** ดับเบิลคลิก `start.bat` แล้วกด "เปิดกล้อง" (หรือรัน `.venv\Scripts\python.exe src\server.py` แล้วเปิด http://127.0.0.1:8770)

## ผลทดสอบ

ทุกชุดเป็นภาพที่ไม่ได้ใช้เทรนโมเดลใหม่ และทั้งสองโมเดลทายภาพชุดเดียวกัน

| ชุดทดสอบ | จำนวนภาพ | โมเดลใหม่ | CNN เดิม (Mini Workshop 2) |
|---|---:|---:|---:|
| คนใหม่ ห้องจริง (HaGRID) | 1,097 | **96.6%** | 43.8% |
| ท่าก้ำกึ่ง เช่น กางสี่นิ้ว (HaGRID) | 562 | **96.1%** | 27.9% |
| ภาพจากแหล่งอื่น (Roboflow) | 65 | **89.2%** | 50.8% |
| ฉากเขียว (ชุด test เดิมของ Workshop) | 329 | 94.8% | **99.7%** |

ท่าอื่นที่ไม่ใช่ 3 ท่านี้ 1,654 ภาพ โมเดลใหม่ตอบว่า "ไม่ใช่" ถูก 94.9% (CNN เดิมไม่มีคำตอบนี้)
เวลาทายราว 25 ms ต่อภาพบน CPU i7-8550U

![เปรียบเทียบ](docs/test_comparison.png)

**อธิบายหลักการและกระบวนการทั้งหมด:** [docs/หลักการและกระบวนการ.md](docs/หลักการและกระบวนการ.md)

## สร้างใหม่ตั้งแต่ต้น

```
py -3.14 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe src\prepare_data.py          # แตกไฟล์ แบ่งคน ตัดภาพมือ
.venv\Scripts\python.exe src\train_classifier.py      # ราว 2 ชั่วโมง
.venv\Scripts\python.exe src\train_detector.py        # ราว 2 ชั่วโมง 10 นาที
.venv\Scripts\python.exe src\export_onnx.py
.venv\Scripts\python.exe src\check_val.py 1500        # เลือกค่าตั้งบน validation
.venv\Scripts\python.exe src\evaluate.py --workshop <โฟลเดอร์ Mini_Workshop_02>
.venv\Scripts\python.exe src\plot_results.py
```

ถ้าการเทรนหยุดกลางทาง ให้รันคำสั่งเดิมซ้ำ จะเทรนต่อจาก epoch ล่าสุด
ข้อมูลดิบต้องวางไว้ที่ `data/hagrid/hagrid-sample-30k-384p.zip` และ `data/roboflow/`

## ที่มาของข้อมูล

- **HaGRID** ตัวอย่าง 30k ภาพ 384p (`hagrid-sample-30k-384p`), CC BY-SA 4.0
- **rock-paper-scissors-2**, Rock Paper Scissors dataset, Roboflow Universe (ผ่าน `Xuban/rock-paper-scissors-roboflow`), CC BY 4.0

ถ้าจะเผยแพร่โปรเจกต์นี้ ต้องให้เครดิตทั้งสองชุดและตรวจเงื่อนไข share-alike ของ HaGRID ก่อน
