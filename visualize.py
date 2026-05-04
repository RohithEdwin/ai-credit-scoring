from sklearn.tree import plot_tree
import matplotlib.pyplot as plt

plt.figure(figsize=(15,8))
plot_tree(model, feature_names=['income','electricity','recharge','loan','credit_history'],
          class_names=["Not Eligible","Eligible"], filled=True)
plt.savefig("tree.png")
plt.show()