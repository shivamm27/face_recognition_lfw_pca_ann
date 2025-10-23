from sklearn.datasets import fetch_lfw_people

print("📥 Downloading LFW dataset...")
lfw_people = fetch_lfw_people(min_faces_per_person=50, resize=0.5)
print("✅ Dataset loaded successfully!")
print("Data shape:", lfw_people.data.shape)
print("Number of classes:", len(lfw_people.target_names))
print("Classes:", lfw_people.target_names)


