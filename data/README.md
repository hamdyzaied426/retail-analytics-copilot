# data/

This folder holds **local data files** used by the Retail Analytics Copilot.

## 1. Northwind Database

Typically you will place the **Northwind SQLite database** here, for example:

- `northwind.db`  
  or  
- `northwind.sqlite`

The agent connects to this database to answer questions about:

- orders, customers, products, categories
- revenue, AOV, margins
- campaign performance (based on order dates)

> **Note:**  
> The `.gitignore` in this folder is configured to ignore `*.db` and other large data files.  
> This keeps the Git repo small and lets each user download or generate the database locally.

## 2. Other Data Files (Optional)

You may also place other local data here, such as:

- extra SQLite databases
- CSV exports
- intermediate analysis files

These will be ignored by Git by default. If you need to commit a small sample file,  
use a different extension or update `.gitignore` accordingly.
