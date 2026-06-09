import database

print("Arquivo database usado:")
print(database.__file__)

print("\nFunções encontradas no database:")
print(dir(database))

print("\nTestando função buscar_por_hash:")
print(database.buscar_por_hash)