from sklearn.datasets import load_digits
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import pandas as pd
plt.gray()
digits=load_digits()
# img_arr1=digits.data[0]
# img_arr2=img_arr1.reshape((8,8))
# plt.matshow(img_arr2)
# plt.show()
#import matplotlib.pyplot as plt

for x in range(0,10):
    plt.matshow(digits.images[x])
plt.show()
    #print(digits.images[0])
    #plt.show()
    #print(len(digits.images[0]))
    #arr2=np.array(digits.data[3])+100
    #arr=arr2.reshape((8,8))
    #print(arr)
df = pd.DataFrame()
df.to_csv('digits.csv')
print("CSV file saved successfully!")

