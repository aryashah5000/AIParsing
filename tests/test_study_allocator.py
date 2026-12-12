import unittest


class StudyAllocatorTests(unittest.TestCase):
    def test_disables_inherited_expandable_segments_preserving_other_settings(self):
        from utils.study_allocator import configure_allocator
        env = {'PYTORCH_CUDA_ALLOC_CONF': 'max_split_size_mb:128,expandable_segments:True',
               'UNRELATED': 'unchanged'}
        record = configure_allocator(env)
        self.assertEqual(record['inherited']['PYTORCH_CUDA_ALLOC_CONF'],
                         'max_split_size_mb:128,expandable_segments:True')
        for key in ('PYTORCH_ALLOC_CONF', 'PYTORCH_CUDA_ALLOC_CONF', 'PYTORCH_HIP_ALLOC_CONF'):
            self.assertEqual(env[key], 'max_split_size_mb:128,expandable_segments:False')
        self.assertEqual(env['UNRELATED'], 'unchanged')

    def test_pins_default_and_respects_primary_alias_including_empty_config(self):
        from utils.study_allocator import configure_allocator
        for initial, expected in [
            ({}, 'expandable_segments:False'),
            ({'PYTORCH_ALLOC_CONF': '', 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'},
             'expandable_segments:False'),
            ({'PYTORCH_ALLOC_CONF': 'max_split_size_mb:64',
              'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'},
             'max_split_size_mb:64,expandable_segments:False'),
        ]:
            self.assertEqual(configure_allocator(initial)['effective'], expected)


class CheckpointCachingEnvironmentTests(unittest.TestCase):
    def test_restores_both_aliases_and_removes_stale_flags(self):
        from utils.study_allocator import restore_memory_caching_environment
        env = {'PYTORCH_NO_CUDA_MEMORY_CACHING': '0', 'UNRELATED': 'keep'}
        record = {'PYTORCH_NO_CUDA_MEMORY_CACHING': '1',
                  'PYTORCH_NO_HIP_MEMORY_CACHING': '1'}
        restore_memory_caching_environment(env, record)
        self.assertEqual({key: env.get(key) for key in record}, record)
        restore_memory_caching_environment(env, dict.fromkeys(record))
        self.assertEqual(env, {'UNRELATED': 'keep'})

    def test_rejects_late_change_without_partially_mutating_environment(self):
        from utils.study_allocator import restore_memory_caching_environment
        record = {'PYTORCH_NO_CUDA_MEMORY_CACHING': '1',
                  'PYTORCH_NO_HIP_MEMORY_CACHING': '1'}
        env = {'PYTORCH_NO_CUDA_MEMORY_CACHING': '0'}
        before = env.copy()
        with self.assertRaises(RuntimeError):
            restore_memory_caching_environment(env, record, gpu_initialized=True)
        self.assertEqual(env, before)
        restore_memory_caching_environment(record.copy(), record, gpu_initialized=True)

    def test_rejects_unrelated_checkpoint_environment_keys(self):
        from utils.study_allocator import restore_memory_caching_environment
        env = {}
        with self.assertRaises(ValueError):
            restore_memory_caching_environment(env, {'LD_PRELOAD': 'unexpected'})
        self.assertEqual(env, {})
