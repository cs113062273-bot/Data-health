"""Load a fixed legacy Keras 2 checkpoint without executing serialized Lambda code."""
import os
os.environ['KERAS_BACKEND']='torch'
import hashlib
import h5py
import json
import keras


class LegacyTranspose(keras.layers.Conv2DTranspose):
    @classmethod
    def from_config(cls,config):
        config=dict(config)
        if config.pop('groups',1)!=1:
            raise ValueError('Unsupported grouped convolution')
        return cls(**config)


class LegacyAttention(keras.layers.MultiHeadAttention):
    @classmethod
    def from_config(cls,config):
        config=dict(config)
        query=config.pop('query_shape')
        key=config.pop('key_shape')
        value=config.pop('value_shape')
        instance=cls(**config)
        instance.build(query_shape=query,value_shape=value,key_shape=key)
        return instance


class AddConstant(keras.layers.Layer):
    def __init__(self,function,**kwargs):
        if function!='__operators__.add':
            raise ValueError(f'Unsupported saved TF operation: {function}')
        super().__init__(**kwargs)
    def call(self,x,y,name=None):
        return x+keras.ops.convert_to_tensor(y,dtype=x.dtype)


class L2Normalize(keras.layers.Layer):
    @classmethod
    def from_config(cls,config):
        # This adapter is only used for the pinned, hash-verified checkpoint.
        # The saved operation is tf.nn.l2_normalize(t, axis=-1).
        # Its serialized Python bytecode is never deserialized or executed.
        if config.get('name')!='lambda':
            raise ValueError('Unexpected serialized Lambda')
        return cls(name=config['name'],trainable=config.get('trainable',True),dtype=config.get('dtype','float32'))
    def call(self,x):
        return x/keras.ops.sqrt(keras.ops.maximum(keras.ops.sum(keras.ops.square(x),axis=-1,keepdims=True),1e-12))


def load_hybrid(path,device='cuda'):
    expected='c33d8f4c5f123c19c2b652a01bb8c4f2ff4418d0c634a592c0833d894244d7f1'
    with open(path,'rb') as stream:
        actual=hashlib.file_digest(stream,'sha256').hexdigest()
    if actual!=expected:
        raise ValueError('The compatibility adapter only supports the pinned checkpoint')
    with h5py.File(path,'r') as stream:
        graph=json.loads(stream.attrs['model_config'])
    for layer in graph['config']['layers']:
        if layer['class_name']=='TFOpLambda':
            layer['inbound_nodes']=[[node] if isinstance(node[0],str) else node for node in layer['inbound_nodes']]
        if layer['class_name']=='MultiHeadAttention':
            converted=[]
            for node in layer['inbound_nodes']:
                query=node[0][:3]
                value=node[0][3]['value']
                def tensor(ref,shape):
                    return {'class_name':'__keras_tensor__','config':{'shape':shape,'dtype':'float32','keras_history':ref}}
                converted.append({'args':[tensor(query,layer['config']['query_shape']),tensor(value,layer['config']['value_shape'])],'kwargs':{}})
            layer['inbound_nodes']=converted
    # Deserialize the graph only after mapping both legacy TF operations to
    # explicit, inspectable standard operations with no learned parameters.
    from keras.src.legacy.saving.saving_utils import model_from_config
    model=model_from_config(graph,custom_objects={'Conv2DTranspose':LegacyTranspose,
        'MultiHeadAttention':LegacyAttention,'TFOpLambda':AddConstant,'Lambda':L2Normalize})
    model.load_weights(path,skip_mismatch=False)
    if model.input_shape!=(None,128,128,1) or model.output_shape!=(None,128,128,1):
        raise ValueError('Unexpected hybrid graph dimensions')
    model.to(device)
    return model
