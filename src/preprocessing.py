def normalize_customers(raw_customers):

    normalized = []

    next_id = max(
        (item["customer_id"] for item in raw_customers),
        default=0
    ) + 1

    for item in raw_customers:

        # Already normalized customer

        if "customer_type" in item:

            normalized.append(item.copy())
            continue

        delivery = item.get("delivery_demand", 0)
        pickup = item.get("pickup_demand", 0)

        # Delivery node

        if delivery > 0:

            delivery_node = item.copy()

            delivery_node["customer_type"] = "delivery"
            delivery_node["weight"] = delivery

            normalized.append(delivery_node)

        # Pickup node

        if pickup > 0:

            pickup_node = item.copy()

            pickup_node["customer_type"] = "pickup"
            pickup_node["weight"] = pickup

            if delivery > 0:

                pickup_node["customer_id"] = next_id
                next_id += 1

            normalized.append(pickup_node)

    return normalized

def validate_customers(customers):

    seen_ids = set()

    for item in customers:

        customer_id = item["customer_id"]

        if customer_id in seen_ids:
            raise ValueError(
                f"Duplicate customer ID: {customer_id}"
            )

        seen_ids.add(customer_id)

        if item["customer_type"] not in (
            "pickup", "delivery"
        ):
            raise ValueError(
                f"Invalid customer type: {customer_id}"
            )

        if item["weight"] <= 0:
            raise ValueError(
                f"Invalid weight: {customer_id}"
            )

    return True
if __name__ == "__main__":

    customers = [
        {
            "customer_id": 1,
            "x": 4.0,
            "y": 5.0,
            "delivery_demand": 3.0,
            "pickup_demand": 2.0
        },
        {
            "customer_id": 2,
            "x": 2.0,
            "y": 3.0,
            "customer_type": "delivery",
            "weight": 4.0
        }
    ]

    result = normalize_customers(customers)

    print("Original customer count:", len(customers))

    print("Normalized node count:", len(result))

    for customer in result:

        print(
            "ID:", customer["customer_id"],
            "Type:", customer["customer_type"],
            "Weight:", customer["weight"],
            "Coordinates:",
            (customer["x"], customer["y"])
        )
        print("\n--- Validation Test ---")

        invalid_customers = [
            {
                "customer_id": 1,
                "customer_type": "pickup",
                "weight": -5
            }
        ]

        try:
            validate_customers(invalid_customers)

        except ValueError as error:
            print("Error detected:", error)