"""Generate the 20 synthetic KYC test images (10 ID cards, 10 utility bills).

    python backends/eval/make_vision_images.py

Every image is plainly marked SYNTHETIC TEST DATA, uses a fictional issuer and no
government emblem or real utility brand. Names, CNIC numbers and addresses are made
up (the first ones match the corebank demo personas so the address-update demo works).
Writes backends/eval/vision/*.jpg and labels.jsonl (the ground truth).
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT = Path(__file__).parent / "vision"
FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")


def font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(str(FONT_DIR / name), size)
    except OSError:
        return ImageFont.load_default(size)


PEOPLE = [
    # (name, father, cnic, dob, address, city) - first three are corebank personas
    (
        "Ayesha Khan",
        "Tariq Khan",
        "42101-1234567-2",
        "12/03/1994",
        "Flat 7, Block 4, Clifton",
        "Karachi",
    ),
    (
        "Bilal Ahmed",
        "Naveed Ahmed",
        "35202-7654321-3",
        "05/08/1990",
        "House 45, Street 9, Model Town",
        "Lahore",
    ),
    (
        "Fatima Malik",
        "Javed Malik",
        "61101-2468024-6",
        "21/11/1998",
        "House 3, Street 22, G-10/2",
        "Islamabad",
    ),
    (
        "Usman Qureshi",
        "Asif Qureshi",
        "42201-5550192-7",
        "09/01/1987",
        "House 88, Phase 5, DHA",
        "Karachi",
    ),
    (
        "Hira Siddiqui",
        "Kamran Siddiqui",
        "35201-8812230-4",
        "30/06/1996",
        "House 14, Block C, Johar Town",
        "Lahore",
    ),
    (
        "Saad Raza",
        "Imran Raza",
        "37405-3321098-1",
        "17/04/1992",
        "House 61, Street 5, Bahria Town Phase 4",
        "Rawalpindi",
    ),
    (
        "Maryam Iqbal",
        "Shahid Iqbal",
        "42301-6678341-8",
        "02/12/2000",
        "Flat 302, Saima Arcade, North Nazimabad",
        "Karachi",
    ),
    (
        "Hamza Butt",
        "Arshad Butt",
        "34101-4456782-5",
        "25/09/1985",
        "House 9, Satellite Town",
        "Gujranwala",
    ),
    (
        "Sana Mirza",
        "Waqar Mirza",
        "17301-9087654-2",
        "14/02/1993",
        "House 27, University Town",
        "Peshawar",
    ),
    (
        "Zain Abbasi",
        "Farhan Abbasi",
        "61101-3345120-9",
        "08/07/1999",
        "House 112, Street 40, F-11/1",
        "Islamabad",
    ),
]

BILL_PEOPLE = [
    # (name, address, city, amount, due date) - first is Ayesha's new address
    ("Ayesha Khan", "House 21, Street 3, Block 2, PECHS", "Karachi", 8450, "2026-12-24"),
    ("Bilal Ahmed", "House 7, Block F, Gulberg III", "Lahore", 12380, "2026-12-20"),
    ("Fatima Malik", "Flat 5, Sector E-11/3", "Islamabad", 3920, "2026-12-18"),
    ("Usman Qureshi", "House 88, Phase 5, DHA", "Karachi", 27615, "2026-12-22"),
    ("Hira Siddiqui", "House 14, Block C, Johar Town", "Lahore", 6075, "2026-12-19"),
    ("Saad Raza", "House 61, Street 5, Bahria Town Phase 4", "Rawalpindi", 9810, "2026-12-26"),
    ("Maryam Iqbal", "Flat 302, Saima Arcade, North Nazimabad", "Karachi", 4460, "2026-12-21"),
    ("Hamza Butt", "House 9, Satellite Town", "Gujranwala", 15240, "2026-12-23"),
    ("Sana Mirza", "House 27, University Town", "Peshawar", 7380, "2026-12-17"),
    ("Zain Abbasi", "House 112, Street 40, F-11/1", "Islamabad", 2195, "2026-12-27"),
]


def banner(d: ImageDraw.ImageDraw, w: int, y: int, text: str) -> None:
    d.rectangle([0, y, w, y + 34], fill=(200, 30, 30))
    d.text((w // 2, y + 17), text, font=font(18, True), fill="white", anchor="mm")


def degrade(img: Image.Image, rng: random.Random) -> Image.Image:
    """Make it look like a phone photo: slight rotation, blur, background."""
    angle = rng.uniform(-6, 6)
    bg = (rng.randint(90, 160),) * 3
    img = img.rotate(angle, expand=True, fillcolor=bg, resample=Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (img.width + 80, img.height + 80), bg)
    canvas.paste(img, (40, 40))
    if rng.random() < 0.5:
        canvas = canvas.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 1.0)))
    return canvas


def id_card(p: tuple, rng: random.Random) -> Image.Image:
    name, father, cnic, dob, address, city = p
    w, h = 860, 540
    img = Image.new("RGB", (w, h), (226, 240, 228))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w, 70], fill=(20, 90, 60))
    d.text(
        (24, 35),
        "RAHBAR DEMO IDENTITY CARD (FICTIONAL)",
        font=font(26, True),
        fill="white",
        anchor="lm",
    )
    banner(d, w, 70, "SYNTHETIC TEST DATA - NOT AN IDENTITY DOCUMENT")
    d.rectangle([28, 130, 228, 370], outline=(60, 60, 60), width=2, fill=(200, 210, 205))
    d.text((128, 250), "PHOTO", font=font(22), fill=(110, 110, 110), anchor="mm")
    rows = [
        ("Name", name),
        ("Father Name", father),
        ("Identity Number", cnic),
        ("Date of Birth", dob),
        ("Address", address),
        ("City", city),
    ]
    y = 125
    for label, value in rows:
        d.text((260, y), label, font=font(17), fill=(70, 70, 70))
        d.text((260, y + 22), value, font=font(25, True), fill=(10, 10, 10))
        y += 62
    return degrade(img, rng)


def bill(p: tuple, i: int, rng: random.Random) -> Image.Image:
    name, address, city, amount, due = p
    w, h = 760, 980
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w, 90], fill=(240, 160, 30))
    d.text(
        (24, 45),
        "MetroGrid Power (fictional utility)",
        font=font(28, True),
        fill="black",
        anchor="lm",
    )
    banner(d, w, 90, "SYNTHETIC TEST DATA - NOT A REAL BILL")
    ref = f"{rng.randint(10, 99)} {rng.randint(10000, 99999)} {rng.randint(1000000, 9999999)}"
    units = rng.randint(120, 900)
    rows = [
        ("ELECTRICITY BILL", "November 2026"),
        ("Consumer Name", name),
        ("Address", address),
        ("City", city),
        ("Reference No", ref),
        ("Units Consumed", str(units)),
        ("Issue Date", "2026-12-05"),
        ("Due Date", due),
        ("Amount Payable Within Due Date", f"PKR {amount:,}"),
        ("Amount Payable After Due Date", f"PKR {round(amount * 1.1):,}"),
    ]
    y = 150
    for label, value in rows:
        d.text((40, y), label, font=font(18), fill=(80, 80, 80))
        d.text((40, y + 24), value, font=font(26, True), fill="black")
        d.line([40, y + 62, w - 40, y + 62], fill=(220, 220, 220))
        y += 78
    return degrade(img, rng)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(7)  # noqa: S311 - synthetic images, not crypto
    labels = []
    for i, p in enumerate(PEOPLE, 1):
        f = f"id_{i:02d}.jpg"
        id_card(p, rng).save(OUT / f, quality=82)
        labels.append(
            {
                "file": f,
                "doc_type": "cnic",
                "name": p[0],
                "cnic": p[2],
                "address": f"{p[4]}, {p[5]}",
                "city": p[5],
                "bill_amount": None,
                "due_date": None,
            }
        )
    for i, p in enumerate(BILL_PEOPLE, 1):
        f = f"bill_{i:02d}.jpg"
        bill(p, i, rng).save(OUT / f, quality=82)
        labels.append(
            {
                "file": f,
                "doc_type": "utility_bill",
                "name": p[0],
                "cnic": None,
                "address": f"{p[1]}, {p[2]}",
                "city": p[2],
                "bill_amount": float(p[3]),
                "due_date": p[4],
            }
        )
    with open(OUT / "labels.jsonl", "w") as fh:
        for row in labels:
            fh.write(json.dumps(row) + "\n")
    print(f"wrote {len(labels)} images to {OUT}")


if __name__ == "__main__":
    main()
