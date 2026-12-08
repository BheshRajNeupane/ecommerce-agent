"""Demo data for AI-only testing: products, FAQ/policy chunks and reviews → Qdrant.

Real data comes from Nest (BullMQ embed jobs). This lets you test search, shopping list and
RAG before Nest exists. Run on startup with SEED_DEMO_DATA=true, or:

    python -m ai_service.cli seed-demo
"""

from __future__ import annotations

from typing import Any

from ai_service.core.flow import flow
from ai_service.retrieval.vector_search import point_id, upsert

# category values are lowercase: retrieval/filters.py lowercases the category filter
PRODUCTS: list[dict[str, Any]] = [
    {"product_id": "p101", "title": "Goldstar School Shoes Black", "category": "shoes", "brand": "Goldstar", "price_npr": 1800, "rating": 4.4, "description": "Black leather-look school shoes, sizes 30-42, durable sole."},
    {"product_id": "p102", "title": "Bata Kids School Shoes", "category": "shoes", "brand": "Bata", "price_npr": 2600, "rating": 4.6, "description": "Comfortable black school shoes for kids with velcro strap."},
    {"product_id": "p103", "title": "Caliber Trekking Shoes Waterproof", "category": "shoes", "brand": "Caliber", "price_npr": 4500, "rating": 4.3, "description": "Waterproof trekking and hiking shoes with ankle support."},
    {"product_id": "p104", "title": "Nike Running Shoes Revolution", "category": "shoes", "brand": "Nike", "price_npr": 8900, "rating": 4.7, "description": "Lightweight running shoes, breathable mesh."},
    {"product_id": "p105", "title": "Rubber Sandals (Chappal) Unisex", "category": "shoes", "brand": "Paragon", "price_npr": 450, "rating": 4.0, "description": "Everyday rubber sandals chappal."},
    {"product_id": "p201", "title": "Milton Steel Water Bottle 750ml", "category": "bottles", "brand": "Milton", "price_npr": 950, "rating": 4.5, "description": "Stainless steel water bottle, leak proof, 750 ml."},
    {"product_id": "p202", "title": "Plastic Kids Water Bottle 500ml", "category": "bottles", "brand": "Cello", "price_npr": 280, "rating": 4.1, "description": "BPA free plastic water bottle for school kids."},
    {"product_id": "p203", "title": "Insulated Thermos Flask 1L", "category": "bottles", "brand": "Milton", "price_npr": 1650, "rating": 4.6, "description": "Keeps tea hot for 24 hours, 1 litre flask."},
    {"product_id": "p301", "title": "Classmate Notebook 200 pages Ruled", "category": "stationery", "brand": "Classmate", "price_npr": 120, "rating": 4.5, "description": "Single line ruled notebook, 200 pages, school copy."},
    {"product_id": "p302", "title": "Nepali Kagaj Copy 100 pages", "category": "stationery", "brand": "Local", "price_npr": 60, "rating": 4.0, "description": "Budget exercise copy book 100 pages."},
    {"product_id": "p303", "title": "Doms Pencil Pack of 10", "category": "stationery", "brand": "Doms", "price_npr": 150, "rating": 4.7, "description": "HB pencils pack of 10 with eraser and sharpener."},
    {"product_id": "p304", "title": "Reynolds Blue Ball Pen Pack of 5", "category": "stationery", "brand": "Reynolds", "price_npr": 100, "rating": 4.4, "description": "Smooth blue ballpoint pens, pack of 5."},
    {"product_id": "p305", "title": "Geometry Box Camlin", "category": "stationery", "brand": "Camlin", "price_npr": 350, "rating": 4.3, "description": "Geometry set with compass, protractor, scale."},
    {"product_id": "p306", "title": "Scientific Calculator Casio fx-82MS", "category": "stationery", "brand": "Casio", "price_npr": 1450, "rating": 4.8, "description": "Scientific calculator for school and college."},
    {"product_id": "p401", "title": "School Backpack 30L Blue", "category": "bags", "brand": "Wildcraft", "price_npr": 2200, "rating": 4.5, "description": "Blue school bag backpack with 3 compartments, water resistant."},
    {"product_id": "p402", "title": "Kids Cartoon School Bag", "category": "bags", "brand": "Local", "price_npr": 900, "rating": 3.9, "description": "Small cartoon print school bag (jhola) for kids."},
    {"product_id": "p403", "title": "Trekking Rucksack 50L", "category": "bags", "brand": "Sherpa Adventure", "price_npr": 6500, "rating": 4.6, "description": "50 litre rucksack for trekking with rain cover."},
    {"product_id": "p501", "title": "Samsung Galaxy A15 Mobile Phone", "category": "electronics", "brand": "Samsung", "price_npr": 24999, "rating": 4.4, "description": "6.5 inch display, 128GB storage, 5000mAh battery."},
    {"product_id": "p502", "title": "Redmi Note 13 Mobile Phone", "category": "electronics", "brand": "Xiaomi", "price_npr": 29999, "rating": 4.5, "description": "AMOLED display, 108MP camera, fast charging."},
    {"product_id": "p503", "title": "Boat Wireless Earbuds Airdopes", "category": "electronics", "brand": "boAt", "price_npr": 2999, "rating": 4.2, "description": "Bluetooth earbuds with 40 hour playback."},
    {"product_id": "p504", "title": "Casio Digital Watch (Ghadi)", "category": "electronics", "brand": "Casio", "price_npr": 3200, "rating": 4.6, "description": "Water resistant digital wrist watch with alarm."},
    {"product_id": "p601", "title": "School Uniform Shirt White", "category": "clothing", "brand": "Local", "price_npr": 650, "rating": 4.0, "description": "White cotton school uniform shirt, all sizes."},
    {"product_id": "p602", "title": "Warm Fleece Jacket Men", "category": "clothing", "brand": "North Face", "price_npr": 5500, "rating": 4.4, "description": "Warm fleece jacket for winter and trekking."},
    {"product_id": "p603", "title": "Dhaka Topi Traditional Cap", "category": "clothing", "brand": "Palpali", "price_npr": 800, "rating": 4.8, "description": "Traditional Nepali Dhaka topi cap."},
]

DOCUMENTS: list[dict[str, Any]] = [
    {"doc_id": "faq-return", "title": "Return policy", "doc_type": "policy", "text": "You can return most items within 7 days of delivery if unused and in original packaging. Electronics have a 3 day return window. Refunds go back to the original payment method within 5-7 working days."},
    {"doc_id": "faq-shipping", "title": "Shipping and delivery charges", "doc_type": "policy", "text": "Delivery inside Kathmandu valley takes 1-2 days and costs Rs 100. Outside the valley takes 3-5 days and costs Rs 150-250. Orders above Rs 3000 get free delivery inside the valley."},
    {"doc_id": "faq-payment", "title": "Payment methods", "doc_type": "faq", "text": "We accept eSewa, Khalti, mobile banking, debit/credit cards and cash on delivery (COD). COD is available for orders up to Rs 20000."},
    {"doc_id": "faq-warranty", "title": "Warranty", "doc_type": "policy", "text": "Electronics carry the brand's official warranty (usually 1 year). Keep the invoice; warranty claims are handled by the brand service centre."},
    {"doc_id": "faq-exchange", "title": "Size exchange", "doc_type": "policy", "text": "Shoes and clothing can be exchanged for a different size within 7 days. The exchange delivery is free once per order."},
]

REVIEWS: list[dict[str, Any]] = [
    {"review_id": "r1", "product_id": "p101", "rating": 5, "text": "Good quality school shoes, my son used them for a full year."},
    {"review_id": "r2", "product_id": "p101", "rating": 3, "text": "Sole is fine but size runs small, order one size up."},
    {"review_id": "r3", "product_id": "p201", "rating": 5, "text": "Bottle does not leak at all, keeps water cool."},
    {"review_id": "r4", "product_id": "p501", "rating": 4, "text": "Battery life is excellent, camera average in low light."},
]


def _product_text(p: dict[str, Any]) -> str:
    return f"{p['title']}. {p['brand']}. {p['category']}. {p['description']}"


async def seed_demo_data(qdrant: Any, embedder: Any) -> dict[str, int]:
    flow("seed_demo_data", inp={"products": len(PRODUCTS), "documents": len(DOCUMENTS), "reviews": len(REVIEWS)},
         next_="embed texts → upsert into Qdrant collections")

    texts = [_product_text(p) for p in PRODUCTS]
    vectors = await embedder.aembed_documents(texts)
    await upsert(qdrant, "products", [
        {
            "id": point_id("product", p["product_id"]),
            "vector": v,
            "payload": {**p, "text": t, "status": "active", "vendor_id": "v1", "vendor_name": "Demo Store"},
        }
        for p, t, v in zip(PRODUCTS, texts, vectors, strict=True)
    ])

    vectors = await embedder.aembed_documents([d["text"] for d in DOCUMENTS])
    await upsert(qdrant, "documents", [
        {"id": point_id("doc", d["doc_id"]), "vector": v,
         "payload": {**d, "source": f"faq:{d['doc_id']}", "locale": "en"}}
        for d, v in zip(DOCUMENTS, vectors, strict=True)
    ])

    vectors = await embedder.aembed_documents([r["text"] for r in REVIEWS])
    await upsert(qdrant, "reviews", [
        {"id": point_id("review", r["review_id"]), "vector": v, "payload": r}
        for r, v in zip(REVIEWS, vectors, strict=True)
    ])

    counts = {"products": len(PRODUCTS), "documents": len(DOCUMENTS), "reviews": len(REVIEWS)}
    flow("seed_demo_data done", out=counts, next_="API ready to search")
    return counts
