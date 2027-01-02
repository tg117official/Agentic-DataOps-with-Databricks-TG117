# EcomSphere sales pipeline requirements

## Business goal

The sales team needs trusted daily sales figures. A figure is trusted only if every order behind it passed the quality rules.

## Sources

| Source | Type | Key |
|---|---|---|
| `customer` | Database table | `customer_id` |
| `product_variant` | Database table | `product_variant_id` |
| `orders` | Database table | `order_id` |
| `order_item` | Database table | `order_item_id` |
| `payment` | Database table | `payment_id` |
| `shipment` | Database table | `shipment_id` |
| `order_event` | JSON files | `event_id` |

## Business rules

- An order is valid when `grand_total_amount` equals `total_item_amount - total_discount_amount + total_tax_amount + total_shipping_amount`. A difference of up to 0.01 is allowed.
- An order item is valid only when its order is valid.
- Sales amount is the sum of `line_total_amount` for valid order items.
- The sales table holds one row per order item.
- One order can have more than one payment and more than one shipment. These must not repeat sales rows.

## Engineering requirements

- **Metadata-driven ingestion:** one configuration table lists the sources. Shared code reads it.
- **Layers:** Bronze keeps source values unchanged. Silver holds valid records. Gold serves the sales figures.
- **Quarantine:** an invalid record is kept with the reason. It is not deleted.
- **Reconciliation:** record counts and amounts are compared between layers before figures are used.
- **Safe rerun:** running the same input again does not add duplicate rows.
- **Isolation:** the pipeline writes only to its own schema. It never changes a source table.
