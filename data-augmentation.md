def augmentate(save_dir, x, y, purpose_num, data_gen):

    IMG_SIZE = 60                              
    BATCH_SIZE = 10
    augmetated_x = np.empty((0, IMG_SIZE, IMG_SIZE, 3))
    augmentated_y = np.empty((0, 2))
    repeat_num = purpose_num // BATCH_SIZE
    print(repeat_num)
    i = 0
#     for batch in data_gen.flow(x, y, batch_size=BATCH_SIZE,
#                             save_to_dir=save_dir, save_prefix='augumented', save_format='png'):
    for batch in data_gen.flow(x, y, batch_size=BATCH_SIZE):
        x_partial = batch[0]
        y_partial = batch[1]
        augmetated_x = np.concatenate([augmetated_x, x_partial], axis=0)
        augmentated_y = np.concatenate([augmentated_y, y_partial], axis=0)
        
        for xx, yy in zip(x_partial, y_partial):
            plt.imshow(xx)
            plt.title(np.argmax(yy))
            plt.show()
   
        i += 1
        time.sleep(1)
        print('i: ', i)
        if i == repeat_num:
            break  # 停止しないと無限ループ
            
    return augmetated_x, augmentated_y