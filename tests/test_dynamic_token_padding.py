import os
import unittest
from unittest.mock import patch

from CryoNetRefine.model.engine import _crop_feature_token_limit


class DynamicTokenPaddingTest(unittest.TestCase):
    def test_default_preserves_fixed_padding(self):
        env = dict(os.environ)
        env.pop("CRYONET_REFINE_DYNAMIC_TOKEN_PADDING", None)
        with patch.dict(os.environ, env, clear=True):
            self.assertEqual(_crop_feature_token_limit(4000, 1896), 4000)
            self.assertIsNone(_crop_feature_token_limit(0, 1896))

    def test_enabled_uses_actual_crop_size(self):
        with patch.dict(
            os.environ, {"CRYONET_REFINE_DYNAMIC_TOKEN_PADDING": "true"}
        ):
            self.assertEqual(_crop_feature_token_limit(4000, 1896), 1896)

    def test_invalid_value_is_rejected(self):
        with patch.dict(
            os.environ, {"CRYONET_REFINE_DYNAMIC_TOKEN_PADDING": "sometimes"}
        ):
            with self.assertRaisesRegex(ValueError, "must be a boolean"):
                _crop_feature_token_limit(4000, 1896)


if __name__ == "__main__":
    unittest.main()
