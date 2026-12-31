# ค้อน กระดาษ กรรไกร ผ่านเว็บแคม

ทำท่ามือหน้ากล้อง แล้วโปรแกรมจะทายว่าเป็นค้อน กระดาษ หรือกรรไกร โดยไม่ต้องมีฉากเขียว
โมเดลทั้งสองตัว **เทรนเองตั้งแต่ต้น (train from scratch)** ไม่ได้ต่อยอดจากโมเดล pretrained และทำงานในเครื่องทั้งหมด ภาพจากกล้องไม่ถูกส่งออกไปไหน

## วิธีใช้

**ครั้งแรก** ติดตั้งก่อน (ต้องมี Python 3.14 บน Windows) เปิด terminal ในโฟลเดอร์นี้แล้วรัน

```
py -3.14 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**ติดตั้งแล้ว** ดับเบิลคลิก `start.bat` แล้วกด "เปิดกล้อง" (หรือรัน `.venv\Scripts\python.exe src\server.py` แล้วเปิด http://127.0.0.1:8770)

## ผลทดสอบ

ภาพทดสอบทั้งหมดไม่ได้ใช้เทรนโมเดลใหม่ และให้ทั้งสองโมเดลทายภาพชุดเดียวกัน

| ชุดทดสอบ | จำนวนภาพ | โมเดลใหม่ | CNN เดิม (Mini Workshop 2) |
|---|---:|---:|---:|
| คนที่โมเดลไม่เคยเห็น ถ่ายในห้องจริง (HaGRID) | 1,097 | **96.6%** | 43.8% |
| ท่าที่กำกวม เช่น กางสี่นิ้ว (HaGRID) | 562 | **96.1%** | 27.9% |
| ภาพจากแหล่งอื่น (Roboflow) | 65 | **89.2%** | 50.8% |
| ฉากเขียว (ชุด test เดิมของ Workshop) | 329 | 94.8% | **99.7%** |

กับภาพท่าอื่นที่ไม่ใช่ 3 ท่านี้อีก 1,654 ภาพ โมเดลใหม่ตอบถูกว่า "ไม่ใช่" 94.9% (CNN เดิมไม่มีคำตอบนี้ให้เลือก)
ใช้เวลาทายประมาณ 25 ms ต่อภาพบน CPU i7-8550U

![เปรียบเทียบ](docs/test_comparison.png)

**อธิบายหลักการและกระบวนการทั้งหมด:** [docs/หลักการและกระบวนการ.md](docs/หลักการและกระบวนการ.md)

## เทรนใหม่เองตั้งแต่ต้น

```
py -3.14 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe src\prepare_data.py          # แตกไฟล์ แบ่งชุดข้อมูลตามคน ตัดภาพมือ
.venv\Scripts\python.exe src\train_classifier.py      # ราว 2 ชั่วโมง
.venv\Scripts\python.exe src\train_detector.py        # ราว 2 ชั่วโมง 10 นาที
.venv\Scripts\python.exe src\export_onnx.py
.venv\Scripts\python.exe src\check_val.py 1500        # เลือกค่า threshold และการซูมจากชุด validation
.venv\Scripts\python.exe src\evaluate.py --workshop <โฟลเดอร์ Mini_Workshop_02>
.venv\Scripts\python.exe src\plot_results.py
```

ถ้าการเทรนหยุดกลางทาง ให้รันคำสั่งเดิมซ้ำ โปรแกรมจะเทรนต่อจาก epoch ล่าสุด
ข้อมูลดิบต้องวางไว้ที่ `data/hagrid/hagrid-sample-30k-384p.zip` และ `data/roboflow/`

## ที่มาของข้อมูล

โมเดลเทรนจากชุดข้อมูลสองชุดนี้ (ไม่มีไฟล์ภาพอยู่ใน repo)

- **HaGRID - HAnd Gesture Recognition Image Dataset** โดย Alexander Kapitanov, Andrey Makhlyarchuk, Karina Kvanchiani
  - ต้นทาง: https://github.com/hukenovs/hagrid
  - ชุดย่อที่ใช้ (31,833 ภาพ ย่อเหลือ 384p) โดย cj-mills: https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p
  - สัญญาอนุญาต: [ฉบับของ HaGRID เอง](https://github.com/hukenovs/hagrid/blob/master/license/en_us.pdf) ซึ่งดัดแปลงจาก CC BY-SA 4.0
- **Rock Paper Scissors dataset** โดย rock-paper-scissors-2, Roboflow Universe
  - ต้นทาง: https://universe.roboflow.com/rock-paper-scissors-2/rock-paper-scissors-bwev7
  - ใช้ฉบับที่ Xuban จัดชุดใหม่: https://huggingface.co/datasets/Xuban/rock-paper-scissors-roboflow
  - สัญญาอนุญาต: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

สิ่งที่โปรเจกต์นี้ปรับจากข้อมูลต้นฉบับ: ตัดภาพเฉพาะมือ ย่อขนาด จัดกลุ่มท่าใหม่ และแบ่งชุดเทรน/ทดสอบใหม่
เจ้าของชุดข้อมูลไม่ได้มีส่วนร่วมกับโปรเจกต์นี้ และไม่ได้ให้การรับรอง

## สัญญาอนุญาต

- **โค้ดและเอกสาร:** [MIT](LICENSE)
- **ไฟล์โมเดลใน `models/`:** [CC BY-SA 4.0](models/LICENSE) ([สรุปย่อ](https://creativecommons.org/licenses/by-sa/4.0/)) ใช้และดัดแปลงต่อได้ โดยให้เครดิตโปรเจกต์นี้กับชุดข้อมูลข้างบน และเผยแพร่ฉบับดัดแปลงด้วยสัญญาเดียวกัน
