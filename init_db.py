from src.database import VectorDBManager

if __name__ == "__main__":
    print("Initializing Vector Database...")
    manager = VectorDBManager()
    manager.initialize_db()
    print("Database initialization complete.")
